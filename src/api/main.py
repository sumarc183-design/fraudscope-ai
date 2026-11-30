"""API FastAPI exposant l'agent d'investigation de fraude."""

import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from src.api.schemas import ClaimRequest, ReportResponse

load_dotenv()

from src.agent.graph import run_investigation  # après load_dotenv

logger = logging.getLogger(__name__)

app = FastAPI(title="FraudScope AI", version="0.2.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/investigate",
    response_model=ReportResponse,
    responses={
        422: {"description": "Dossier mal formé : champ manquant, inconnu, hors bornes ou de mauvais type"},
        503: {"description": "Service d'investigation indisponible (LLM, modèle MLflow ou Qdrant)"},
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
    except Exception as exc:  # toute panne d'un service externe devient une 503 explicite
        logger.exception("Investigation impossible pour %s", request.claim_id)
        raise HTTPException(
            status_code=503,
            detail=f"Service d'investigation indisponible ({type(exc).__name__}). "
                   "Réessayer, ou utiliser offline=true.",
        ) from exc
    return ReportResponse(claim_id=request.claim_id, report=report)
