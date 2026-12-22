"""Operational routes (health, approvals, and incidents views)."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Query, status
from fastapi.responses import JSONResponse

from ops_harness.api.deps import ContainerDep
from ops_harness.api.schemas import (
    ApprovalListResponse,
    ApprovalResponse,
    HealthResponse,
    IncidentListResponse,
    IncidentResponse,
    UpdateIncidentRequest,
)
from ops_harness.domain.enums import ApprovalStatus, IncidentStatus, Severity
from ops_harness.domain.errors import NotFoundError
from ops_harness.observability.logging import bind_log_context

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ops"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
async def get_health(container: ContainerDep) -> JSONResponse:
    connected = await container.storage.ping()
    payload = HealthResponse(
        status="ok" if connected else "degraded",
        storage_backend=container.settings.storage_backend,
        storage_connected=connected,
        llm_provider=container.model_adapter.provider_name,
    )
    http_status = status.HTTP_200_OK if connected else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))


@router.get("/approvals", response_model=ApprovalListResponse)
async def list_approvals(
    container: ContainerDep,
    run_id: str | None = None,
    approval_status: Annotated[ApprovalStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ApprovalListResponse:
    records = await container.storage.list_approvals(
        run_id=run_id,
        status=approval_status,
        limit=limit,
    )
    items = [ApprovalResponse.model_validate(record) for record in records]
    return ApprovalListResponse(items=items, count=len(items))


@router.get("/incidents", response_model=IncidentListResponse)
async def list_incidents(
    container: ContainerDep,
    run_id: str | None = None,
    severity: Severity | None = None,
    incident_status: Annotated[IncidentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> IncidentListResponse:
    records = await container.storage.list_incidents(
        run_id=run_id,
        severity=severity,
        status=incident_status,
        limit=limit,
    )
    items = [IncidentResponse.model_validate(record) for record in records]
    return IncidentListResponse(items=items, count=len(items))


@router.get("/incidents/{incident_id}", response_model=IncidentResponse)
async def get_incident(incident_id: str, container: ContainerDep) -> IncidentResponse:
    record = await container.storage.get_incident(incident_id)
    if record is None:
        raise NotFoundError("Incident", incident_id)
    return IncidentResponse.model_validate(record)


@router.patch("/incidents/{incident_id}", response_model=IncidentResponse)
async def update_incident(
    incident_id: str,
    body: UpdateIncidentRequest,
    container: ContainerDep,
) -> IncidentResponse:
    updated = await container.storage.update_incident(
        incident_id,
        body.model_dump(exclude_unset=True),
    )
    if updated is None:
        raise NotFoundError("Incident", incident_id)

    with bind_log_context(
        component="api",
        run_id=updated.run_id,
        step=0,
    ):
        logger.info(
            "Incident ticket updated by operator",
            extra={
                "event": "incident_updated",
                "incident_id": updated.incident_id,
                "status": updated.status.value,
                "severity": updated.severity.value,
                "updated_fields": sorted(body.model_fields_set),
            },
        )

    return IncidentResponse.model_validate(updated)
