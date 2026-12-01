"""FastAPI API exposing the fraud investigation agent."""

import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from src.api.schemas import ClaimRequest, ReportResponse

load_dotenv()

from src.agent.graph import run_investigation  # after load_dotenv

logger = logging.getLogger(__name__)

app = FastAPI(title="FraudScope AI", version="0.2.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/investigate",
    response_model=ReportResponse,
    responses={
        422: {"description": "Malformed claim: missing, unknown, out-of-range or wrongly typed field"},
        503: {"description": "Investigation service unavailable (LLM, MLflow model or Qdrant)"},
    },
)
def investigate(request: ClaimRequest):
    try:
        report = run_investigation(
            claim_id=request.claim_id,
            claim_data=request.claim_data.model_dump(),
            claim_summary=request.claim_summary,
            offline=request.offline,
        )
    except Exception as exc:  # any external service failure becomes an explicit 503
        logger.exception("Investigation failed for %s", request.claim_id)
        raise HTTPException(
            status_code=503,
            detail=f"Investigation service unavailable ({type(exc).__name__}). "
                   "Retry, or use offline=true.",
        ) from exc
    return ReportResponse(claim_id=request.claim_id, report=report)
