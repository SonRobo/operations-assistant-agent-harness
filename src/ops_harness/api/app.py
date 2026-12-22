"""FastAPI application factory and exception handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ops_harness.api import routes_approval, routes_input_cancel, routes_ops, routes_runs
from ops_harness.config import Settings
from ops_harness.domain.errors import InvalidStateTransitionError, NotFoundError
from ops_harness.runtime import AppContainer, build_container


def create_app(
    container: AppContainer | None = None,
    *,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the FastAPI application bound to an AppContainer."""
    owns_container = container is None
    active_container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if owns_container:
            await active_container.startup(fail_fast=False)
        try:
            yield
        finally:
            if owns_container:
                await active_container.shutdown()

    app = FastAPI(
        title="Operations Assistant Agent Harness",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.container = active_container

    cors_origins = active_container.settings.cors_origins_list
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials="*" not in cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(NotFoundError)
    async def _handle_not_found(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": exc.message, "error": exc.to_detail().model_dump(mode="json")},
        )

    @app.exception_handler(InvalidStateTransitionError)
    async def _handle_conflict(
        _request: Request,
        exc: InvalidStateTransitionError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": exc.message, "error": exc.to_detail().model_dump(mode="json")},
        )

    app.include_router(routes_ops.router, prefix="/api/v1")
    app.include_router(routes_runs.router, prefix="/api/v1")
    app.include_router(routes_approval.router, prefix="/api/v1")
    app.include_router(routes_input_cancel.router, prefix="/api/v1")
    return app
