"""FastAPI application entrypoint."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.errors import register_exception_handlers
from app.services.run_manager import RunManager


def _configure_logging() -> None:
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    _configure_logging()
    cfg = settings or get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Agentic Research Assistant: Intelligent Multi-Source Knowledge Synthesis Platform",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.run_manager = RunManager(cfg)
    register_exception_handlers(app)
    app.include_router(api_router)

    @app.get("/")
    async def root():
        return {
            "name": cfg.app_name,
            "version": cfg.app_version,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
