"""API FastAPI exposant l'agent d'investigation de fraude."""

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()

from src.agent.graph import run_investigation

app = FastAPI(title="FraudScope AI", version="0.1.0")


class ClaimRequest(BaseModel):
    claim_id: str
    claim_data: dict
    claim_summary: str
    offline: bool | None = None


class ReportResponse(BaseModel):
    claim_id: str
    report: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/investigate", response_model=ReportResponse)
def investigate(request: ClaimRequest):
    report = run_investigation(
        claim_id=request.claim_id,
        claim_data=request.claim_data,
        claim_summary=request.claim_summary,
        offline=request.offline,
    )
    return ReportResponse(claim_id=request.claim_id, report=report)
