"""Domain exceptions and consistent API error response helpers."""

from typing import Any, Dict, Optional

from fastapi import status


class AppError(Exception):
    """Base application exception carrying a safe, user-facing message."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INTERNAL_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        hint: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.hint = hint
        self.details = details or {}


class ValidationError(AppError):
    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR", hint: Optional[str] = None) -> None:
        super().__init__(message, code=code, status_code=status.HTTP_400_BAD_REQUEST, hint=hint)


class UnsupportedFormatError(AppError):
    def __init__(self, message: str, *, hint: Optional[str] = "Upload an MP4 or MOV video file.") -> None:
        super().__init__(
            message,
            code="UNSUPPORTED_FORMAT",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            hint=hint,
        )


class PayloadTooLargeError(AppError):
    def __init__(self, message: str, *, hint: Optional[str] = None) -> None:
        super().__init__(
            message,
            code="PAYLOAD_TOO_LARGE",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            hint=hint,
        )


class NotFoundError(AppError):
    def __init__(self, message: str, *, code: str = "NOT_FOUND") -> None:
        super().__init__(message, code=code, status_code=status.HTTP_404_NOT_FOUND)


class DatabaseError(AppError):
    def __init__(self, message: str = "Database operation failed. Please try again shortly.") -> None:
        super().__init__(
            message,
            code="DATABASE_ERROR",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            hint="Verify Supabase PostgreSQL connectivity and credentials.",
        )


class ExternalAPIError(AppError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "EXTERNAL_API_ERROR",
        status_code: int = status.HTTP_502_BAD_GATEWAY,
        hint: Optional[str] = "You can continue using Simulated Patrol or the Preloaded Vision Demo.",
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, hint=hint)


class QuotaExhaustedError(ExternalAPIError):
    def __init__(
        self,
        message: str = "Gemini API quota or rate limit was reached. Processing paused safely.",
    ) -> None:
        super().__init__(
            message,
            code="GEMINI_QUOTA_EXHAUSTED",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            hint="Retry later or switch to Simulated Patrol / Preloaded Vision Demo (no API key required).",
        )


class APINotConfiguredError(ExternalAPIError):
    def __init__(
        self,
        message: str = "Gemini API key is not configured on the backend server.",
    ) -> None:
        super().__init__(
            message,
            code="GEMINI_NOT_CONFIGURED",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            hint="Set GEMINI_API_KEY in backend/.env for fresh uploads, or use the Preloaded Vision Demo / Simulated Patrol.",
        )
