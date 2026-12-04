"""Errors that the API maps to an HTTP status."""


class ServiceUnavailableError(RuntimeError):
    """A dependency of the agent mode (MLflow model, Qdrant, embedding model) is
    unavailable: the request may succeed later or in offline mode (HTTP 503).
    Any other exception is an internal error (HTTP 500)."""
