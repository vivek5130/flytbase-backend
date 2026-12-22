"""OpenCV video validation, ephemeral frame extraction, and Supabase Storage upload."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import httpx

from app.config import get_settings
from app.errors import ExternalAPIError, PayloadTooLargeError, UnsupportedFormatError, ValidationError
from app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ExtractedFrame:
    frame_index: int
    source_frame_number: int
    timestamp_sec: float
    image_path: Path
    image_url: str


@dataclass
class VideoMetadata:
    filename: str
    sha256: str
    size_bytes: int
    duration_sec: float
    fps: float
    total_frames: int
    width: int
    height: int


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_upload_extension(filename: str) -> str:
    settings = get_settings()
    suffix = Path(filename or "").suffix.lower()
    if suffix not in settings.allowed_extensions_set:
        raise UnsupportedFormatError(
            f"Unsupported file format '{suffix or 'unknown'}'. Only MP4 and MOV videos are accepted.",
            hint="Convert your video to .mp4 or .mov and upload again.",
        )
    return suffix


def validate_and_inspect_video(video_path: Path, filename: str) -> VideoMetadata:
    """Validate file size, container readability, duration, and resolution using OpenCV."""
    settings = get_settings()
    size_bytes = video_path.stat().st_size
    if size_bytes <= 0:
        raise ValidationError("Uploaded video file is empty.", code="EMPTY_UPLOAD")
    if size_bytes > settings.max_video_size_bytes:
        raise PayloadTooLargeError(
            f"Video size ({size_bytes / (1024 * 1024):.1f} MB) exceeds maximum limit of {settings.max_video_size_mb} MB.",
            hint=f"Compress or trim your clip under {settings.max_video_size_mb} MB.",
        )

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise UnsupportedFormatError(
                "Could not decode the uploaded video file. It may be corrupted or use an unsupported codec.",
                hint="Re-encode as H.264 MP4 and try again.",
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
            raise ValidationError(
                "Video metadata is invalid (missing FPS, frame count, or dimensions).",
                code="INVALID_VIDEO_METADATA",
            )
        duration_sec = total_frames / fps
        if duration_sec > settings.max_video_duration_sec:
            raise ValidationError(
                f"Video duration ({duration_sec:.1f}s) exceeds maximum limit of {settings.max_video_duration_sec}s.",
                code="VIDEO_TOO_LONG",
                hint=f"Trim the video to {settings.max_video_duration_sec} seconds or shorter.",
            )
    finally:
        cap.release()

    sha256 = compute_sha256(video_path)
    meta = VideoMetadata(
        filename=filename,
        sha256=sha256,
        size_bytes=size_bytes,
        duration_sec=round(duration_sec, 2),
        fps=round(fps, 2),
        total_frames=total_frames,
        width=width,
        height=height,
    )
    logger.info(
        "Validated uploaded video",
        extra={
            "event_data": {
                "filename": filename,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "duration_sec": meta.duration_sec,
                "total_frames": total_frames,
                "resolution": f"{width}x{height}",
            }
        },
    )
    return meta


def _resize_for_storage(frame, max_width: int = 960):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def upload_to_supabase_storage(local_path: Path, remote_key: str, content_type: str) -> str:
    """Upload a video or frame JPEG directly to Supabase Storage and return its public URL."""
    settings = get_settings()
    if not settings.supabase_storage_configured:
        raise ExternalAPIError(
            "Supabase Storage is not configured on the backend server.",
            code="STORAGE_NOT_CONFIGURED",
            status_code=503,
            hint="Set SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, and create the public bucket in Supabase.",
        )

    bucket = settings.supabase_storage_bucket
    base = settings.supabase_url.rstrip("/")
    url = f"{base}/storage/v1/object/{bucket}/{remote_key}"
    headers = {
        "Authorization": f"Bearer {settings.supabase_service_role_key}",
        "apikey": settings.supabase_service_role_key,
        "Content-Type": content_type,
        "x-upsert": "true",
    }
    try:
        data = local_path.read_bytes()
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, content=data)
            if resp.status_code not in (200, 201):
                logger.error(
                    "Supabase Storage upload failed",
                    extra={"event_data": {"status": resp.status_code, "remote_key": remote_key}},
                )
                raise ExternalAPIError(
                    "Failed to upload media file to Supabase Storage.",
                    code="STORAGE_UPLOAD_FAILED",
                    hint="Verify the bucket exists, is public, and SUPABASE_SERVICE_ROLE_KEY is valid.",
                )
            return f"{base}/storage/v1/object/public/{bucket}/{remote_key}"
    except ExternalAPIError:
        raise
    except Exception as exc:
        logger.error(
            "Supabase Storage request errored",
            extra={"event_data": {"error_type": type(exc).__name__, "remote_key": remote_key}},
        )
        raise ExternalAPIError(
            "Could not reach Supabase Storage while uploading media.",
            code="STORAGE_UNREACHABLE",
        ) from exc


def extract_representative_frames(
    *,
    video_path: Path,
    output_dir: Path,
    patrol_id: str,
    target_frames: Optional[int] = None,
) -> List[ExtractedFrame]:
    """Extract evenly spaced representative frames (capped at max_extracted_frames) via OpenCV
    into a temporary directory and upload each JPEG directly to Supabase Storage.
    """
    settings = get_settings()
    desired = min(target_frames or settings.default_target_frames, settings.max_extracted_frames)
    desired = max(1, desired)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValidationError("Unable to open video for frame extraction.", code="VIDEO_READ_ERROR")

    extracted: List[ExtractedFrame] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 1.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            raise ValidationError("Video contains no readable frames.", code="EMPTY_VIDEO")

        count = min(desired, total_frames)
        if count == 1:
            indices = [0]
        else:
            indices = [round(i * (total_frames - 1) / (count - 1)) for i in range(count)]
        unique_indices = list(dict.fromkeys(indices))

        for out_idx, src_idx in enumerate(unique_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("Skipping unreadable frame", extra={"event_data": {"source_frame": src_idx}})
                continue
            resized = _resize_for_storage(frame, max_width=960)
            fname = f"frame_{out_idx:03d}.jpg"
            fpath = output_dir / fname
            cv2.imwrite(str(fpath), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

            ts_sec = round(src_idx / fps, 2)
            image_url = upload_to_supabase_storage(fpath, f"{patrol_id}/{fname}", "image/jpeg")
            extracted.append(
                ExtractedFrame(
                    frame_index=out_idx,
                    source_frame_number=src_idx,
                    timestamp_sec=ts_sec,
                    image_path=fpath,
                    image_url=image_url,
                )
            )
    finally:
        cap.release()

    if not extracted:
        raise ValidationError("No frames could be extracted from the uploaded video.", code="EXTRACTION_FAILED")

    logger.info(
        "Extracted and uploaded representative video frames to Supabase Storage",
        extra={"event_data": {"patrol_id": patrol_id, "extracted_count": len(extracted)}},
    )
    return extracted
