"""FastAPI API exposing the fraud investigation agent."""

import importlib.util
import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from src import __version__
from src.agent.errors import ServiceUnavailableError
from src.api.schemas import ClaimRequest, ReportResponse

load_dotenv()

from src.agent.graph import run_investigation  # after load_dotenv
from src.agent.mode import llm_configured, llm_provider

logger = logging.getLogger(__name__)

app = FastAPI(title="FraudScope AI", version=__version__)


@app.get("/health")
def health():
    """Liveness, plus which modes this process can serve.

    `agent_mode` only says the dependencies are installed and an LLM is
    configured; the MLflow model and Qdrant are checked on the first
    agent-mode request (HTTP 503 when unavailable).
    """
    agent_installed = all(
        importlib.util.find_spec(m) for m in ("langgraph", "langchain_core", "mlflow")
    )
    return {
        "status": "ok",
        "version": __version__,
        "offline_mode": True,
        "agent_mode": agent_installed and llm_configured(),
        "llm_provider": llm_provider() if agent_installed else None,
    }


@app.post(
    "/investigate",
    response_model=ReportResponse,
    responses={
        422: {"description": "Malformed claim: missing, unknown, out-of-range or wrongly typed field"},
        500: {"description": "Internal error (a bug, logged on the server)"},
        503: {"description": "A dependency is unavailable (LLM, MLflow model or Qdrant)"},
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
    except (ServiceUnavailableError, ConnectionError, TimeoutError) as exc:
        logger.warning("Dependency unavailable for %s: %s", request.claim_id, exc)
        raise HTTPException(
            status_code=503,
            detail=f"Investigation service unavailable ({type(exc).__name__}). "
                   "Retry, or use offline=true.",
        ) from exc
    except Exception as exc:
        logger.exception("Investigation failed for %s", request.claim_id)
        raise HTTPException(status_code=500, detail="Internal error.") from exc
    return ReportResponse(claim_id=request.claim_id, report=report)
