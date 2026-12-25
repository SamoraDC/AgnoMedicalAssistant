"""Custom exception classes for the medical assistant system."""


class TriadorError(Exception):
    """Base exception for all medical assistant errors."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(TriadorError):
    """Raised when configuration is invalid or missing."""
    pass


class LLMError(TriadorError):
    """Raised when LLM operations fail."""
    pass


class OCRError(TriadorError):
    """Raised when OCR processing fails."""
    pass


class RAGError(TriadorError):
    """Raised when RAG pipeline operations fail."""
    pass


class ValidationError(TriadorError):
    """Raised when input validation fails."""
    pass
