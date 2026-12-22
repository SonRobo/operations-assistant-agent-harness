"""Decoupled background worker claiming jobs atomically with lease heartbeats."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from uuid import uuid4

from ops_harness.domain.enums import ACTIVE_RUN_STATUSES, RunStatus, TraceEventType
from ops_harness.domain.errors import ErrorCode, ErrorDetail
from ops_harness.domain.models import JobRecord, utc_now
from ops_harness.graph.orchestrator import HarnessOrchestrator
from ops_harness.observability.logging import bind_log_context
from ops_harness.storage.protocol import StorageBundle

logger = logging.getLogger(__name__)


class Worker:
    """Atomically claims queued jobs and executes them through HarnessOrchestrator."""

    def __init__(
        self,
        *,
        storage: StorageBundle,
        orchestrator: HarnessOrchestrator,
        worker_id: str | None = None,
        lease_seconds: int = 60,
        heartbeat_seconds: float = 15.0,
        poll_interval_seconds: float = 0.5,
    ) -> None:
        self.storage = storage
        self.orchestrator = orchestrator
        self.worker_id = worker_id or f"worker-{uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.poll_interval_seconds = poll_interval_seconds

    async def process_next_job(self, *, now: datetime | None = None) -> JobRecord | None:
        """Claim and execute the next eligible job; returns None when queue is idle."""
        job = await self.storage.claim_next_job(
            self.worker_id,
            self.lease_seconds,
            now=now,
        )
        if job is None:
            return None

        thread_id: str | None = job.payload.get("thread_id")
        if thread_id is None:
            run_record = await self.storage.get_run(job.run_id)
            thread_id = run_record.thread_id if run_record is not None else None

        with bind_log_context(
            component="worker",
            run_id=job.run_id,
            job_id=job.job_id,
            thread_id=thread_id,
            step=0,
        ):
            logger.info(
                "Claimed job for processing",
                extra={
                    "event": "job_claimed",
                    "worker_id": self.worker_id,
                    "job_type": job.job_type.value,
                    "attempts": job.attempts,
                    "reclaimed": job.attempts > 1,
                },
            )
            heartbeat_stop = asyncio.Event()
            heartbeat_task = asyncio.create_task(
                self._lease_heartbeat(job.job_id, heartbeat_stop)
            )
            try:
                run_result = await self.orchestrator.execute_job(job)
                if run_result.status == RunStatus.CANCELLED:
                    cancelled = await self.storage.cancel_job(job.job_id, self.worker_id)
                    logger.info(
                        "Job halted because run was cancelled",
                        extra={"event": "job_cancelled", "worker_id": self.worker_id},
                    )
                    return cancelled or job
                completed = await self.storage.complete_job(job.job_id, self.worker_id)
                logger.info(
                    "Completed job",
                    extra={"event": "job_completed", "worker_id": self.worker_id},
                )
                return completed or job
            except Exception as exc:
                error_detail = ErrorDetail(
                    code=ErrorCode.INTERNAL_ERROR,
                    message=str(exc) or exc.__class__.__name__,
                    details={"exception_type": exc.__class__.__name__},
                )
                failed_run = await self.storage.update_run_if_status(
                    job.run_id,
                    expected_statuses=ACTIVE_RUN_STATUSES,
                    status=RunStatus.FAILED,
                    pending_approval_id=None,
                    pending_question=None,
                    error=error_detail,
                    completed_at=utc_now(),
                )
                if failed_run is not None:
                    await self.orchestrator.trace_recorder.record(
                        run_id=job.run_id,
                        job_id=job.job_id,
                        step=failed_run.step_count,
                        event_type=TraceEventType.RUN_FAILED,
                        error=error_detail,
                    )
                failed = await self.storage.fail_job(job.job_id, self.worker_id, error_detail)
                logger.error(
                    "Job failed with unhandled error",
                    extra={
                        "event": "job_failed",
                        "worker_id": self.worker_id,
                        "error_code": error_detail.code.value,
                    },
                )
                return failed or job
            finally:
                heartbeat_stop.set()
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.warning(
                        "Lease heartbeat task terminated with unexpected error",
                        extra={
                            "event": "job_heartbeat_task_error",
                            "worker_id": self.worker_id,
                            "job_id": job.job_id,
                            "error_type": exc.__class__.__name__,
                        },
                    )

    async def _lease_heartbeat(self, job_id: str, stop_event: asyncio.Event) -> None:
        """Periodically renew the job lease while execution is in progress."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.heartbeat_seconds)
                return
            except TimeoutError:
                try:
                    renewed = await self.storage.renew_job_lease(
                        job_id,
                        self.worker_id,
                        self.lease_seconds,
                    )
                except Exception as exc:
                    logger.warning(
                        "Job lease heartbeat renewal failed; retrying on next interval",
                        extra={
                            "event": "job_heartbeat_error",
                            "worker_id": self.worker_id,
                            "job_id": job_id,
                            "error_type": exc.__class__.__name__,
                        },
                    )
                    continue
                if not renewed:
                    return

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        """Continuously poll and process jobs until stop_event is set or cancelled."""
        logger.info(
            "Worker loop started",
            extra={"event": "worker_started", "worker_id": self.worker_id},
        )
        while stop_event is None or not stop_event.is_set():
            try:
                processed = await self.process_next_job()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "Worker poll iteration failed; backing off before retry",
                    extra={
                        "event": "worker_poll_error",
                        "worker_id": self.worker_id,
                        "error_type": exc.__class__.__name__,
                    },
                )
                processed = None
            if processed is None:
                if stop_event is None:
                    await asyncio.sleep(self.poll_interval_seconds)
                else:
                    try:
                        await asyncio.wait_for(
                            stop_event.wait(),
                            timeout=self.poll_interval_seconds,
                        )
                    except TimeoutError:
                        continue
        logger.info(
            "Worker loop stopped",
            extra={"event": "worker_stopped", "worker_id": self.worker_id},
        )
