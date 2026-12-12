"""Custom exception hierarchy and FastAPI error handlers."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class ResearchAssistantError(Exception):
    """Base exception for all domain and integration errors."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, details: str | None = None):
        super().__init__(message)
        self.message = message
        self.details = details


class InvalidQueryError(ResearchAssistantError):
    status_code = 400
    error_code = "invalid_query"


class MissingAPIKeyError(ResearchAssistantError):
    status_code = 503
    error_code = "missing_api_key"


class GroqAPIError(ResearchAssistantError):
    status_code = 502
    error_code = "groq_api_error"


class SearXNGConnectionError(ResearchAssistantError):
    status_code = 502
    error_code = "searxng_connection_error"


class WorkflowExecutionError(ResearchAssistantError):
    status_code = 500
    error_code = "workflow_execution_error"


class IEEEFormattingError(ResearchAssistantError):
    status_code = 500
    error_code = "ieee_formatting_error"


class RunNotFoundError(ResearchAssistantError):
    status_code = 404
    error_code = "run_not_found"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured JSON exception handlers to the FastAPI app."""

    @app.exception_handler(ResearchAssistantError)
    async def handle_domain_error(_request: Request, exc: ResearchAssistantError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )
