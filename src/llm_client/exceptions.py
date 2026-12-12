class LLMClientError(Exception):
    """Base exception for LLM client failures."""


class LLMHTTPError(LLMClientError):
    """Raised on non-2xx HTTP responses (e.g., 401, 429, 503)."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class LLMTruncationError(LLMClientError):
    """Raised when generation halts due to finish_reason == 'length'."""


class LLMContentFilterError(LLMClientError):
    """Raised when generation halts due to finish_reason == 'content_filter'."""
