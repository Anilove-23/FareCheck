"""Receipt auditing, bulk CSV auditing, report download, and priority queue endpoints."""

from typing import Optional

import anyio
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, Response

from app.config import Settings
from app.dependencies import (
    get_app_settings,
    get_report_store,
    read_uploaded_csv,
    require_audit_available,
    verify_api_key,
)
from app.schemas import (
    AuditRequest,
    AuditResponse,
    AuditResultData,
    BulkAuditResponse,
    BulkAuditSummary,
    PriorityQueueResponse,
    PriorityQueueSummary,
)
from app.services.audit_service import AuditService
from app.utils.csv_safety import TempReportStore, dataframe_to_safe_csv_bytes
from app.utils.logger import get_logger

logger = get_logger("routes.audit")
router = APIRouter(prefix="/api/v1/audit", tags=["Auditing"], dependencies=[Depends(verify_api_key)])


@router.post("", response_model=AuditResponse, summary="Audit a single taxi receipt")
async def audit_single_receipt(
    payload: AuditRequest,
    audit_service: AuditService = Depends(require_audit_available),
) -> AuditResponse:
    result = await anyio.to_thread.run_sync(audit_service.audit_single, payload.model_dump())
    logger.info("Single receipt audit completed", extra={"audit_status": result["status"]})
    return AuditResponse(success=True, data=AuditResultData(**result))


@router.post(
    "/bulk",
    response_model=BulkAuditResponse,
    responses={
        200: {
            "content": {
                "application/json": {},
                "text/csv": {},
            },
            "description": "Audit summary JSON with downloadable report_url, or direct sanitized CSV when download=true.",
        }
    },
    summary="Bulk audit taxi receipts from a CSV upload",
)
async def audit_bulk_receipts(
    file: UploadFile = File(..., description="UTF-8 CSV file of raw NYC taxi receipts."),
    download: bool = Query(
        default=False,
        description="If true, return the sanitized CSV report directly instead of summary JSON.",
    ),
    settings: Settings = Depends(get_app_settings),
    audit_service: AuditService = Depends(require_audit_available),
    report_store: TempReportStore = Depends(get_report_store),
):
    df, safe_filename = await read_uploaded_csv(file, settings)
    report_df, summary = await anyio.to_thread.run_sync(audit_service.audit_bulk, df)
    report_name = f"audited_{safe_filename}"

    logger.info(
        "Bulk receipt audit completed",
        extra={
            "total_rows": summary["total_rows"],
            "scored_rows": summary["scored_rows"],
            "coverage_pct": summary["model_coverage_pct"],
            "direct_download": download,
        },
    )

    if download:
        csv_bytes = await anyio.to_thread.run_sync(dataframe_to_safe_csv_bytes, report_df)
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{report_name}"',
                "X-Total-Rows": str(summary["total_rows"]),
                "X-Scored-Rows": str(summary["scored_rows"]),
                "X-Model-Coverage-Pct": str(summary["model_coverage_pct"]),
            },
        )

    stored = await anyio.to_thread.run_sync(report_store.save_dataframe, report_df, report_name)
    payload = BulkAuditSummary(
        **summary,
        report_id=stored.report_id,
        download_url=f"/api/v1/audit/reports/{stored.report_id}",
    )
    return BulkAuditResponse(success=True, data=payload)


@router.get("/reports/{report_id}", summary="Download a generated bulk audit CSV report")
def download_audit_report(
    report_id: str,
    report_store: TempReportStore = Depends(get_report_store),
) -> FileResponse:
    record = report_store.get(report_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audit report not found or has expired.",
        )
    return FileResponse(
        path=str(record.file_path),
        media_type="text/csv; charset=utf-8",
        filename=record.filename,
        headers={"X-Report-Rows": str(record.row_count)},
    )


@router.post(
    "/priority",
    response_model=PriorityQueueResponse,
    summary="Generate ranked priority review queue from uploaded receipts",
)
async def audit_priority_queue(
    file: UploadFile = File(..., description="UTF-8 CSV file of raw NYC taxi receipts."),
    budget: Optional[int] = Query(
        default=None,
        ge=0,
        description="Explicit integer number of receipts to review. Overrides budget_pct.",
    ),
    budget_pct: Optional[float] = Query(
        default=None,
        gt=0.0,
        le=1.0,
        description="Fraction of incoming receipts to review (e.g. 0.01 for 1%). Default uses floor(1%).",
    ),
    download: bool = Query(
        default=False,
        description="If true, return the ranked priority queue CSV directly.",
    ),
    settings: Settings = Depends(get_app_settings),
    audit_service: AuditService = Depends(require_audit_available),
    report_store: TempReportStore = Depends(get_report_store),
):
    df, safe_filename = await read_uploaded_csv(file, settings)
    queue_df, summary = await anyio.to_thread.run_sync(
        audit_service.build_priority_queue, df, budget, budget_pct
    )
    report_name = f"priority_queue_{safe_filename}"

    logger.info(
        "Priority queue generated",
        extra={
            "total_rows": summary["total_rows"],
            "flagged_total": summary["flagged_rows_total"],
            "returned_rows": summary["returned_rows"],
        },
    )

    if download:
        csv_bytes = await anyio.to_thread.run_sync(dataframe_to_safe_csv_bytes, queue_df)
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{report_name}"',
                "X-Total-Rows": str(summary["total_rows"]),
                "X-Returned-Rows": str(summary["returned_rows"]),
            },
        )

    stored = await anyio.to_thread.run_sync(report_store.save_dataframe, queue_df, report_name)
    return PriorityQueueResponse(
        success=True,
        data=PriorityQueueSummary(
            **summary,
            report_id=stored.report_id,
            download_url=f"/api/v1/audit/reports/{stored.report_id}",
        ),
    )
