"""Shared FastAPI route dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from ops_harness.runtime import AppContainer


def get_container(request: Request) -> AppContainer:
    """Resolve the active AppContainer from FastAPI application state."""
    container: AppContainer = request.app.state.container
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]
