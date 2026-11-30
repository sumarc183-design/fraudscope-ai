"""
Contrat strict de l'API : un dossier mal formé est refusé en 422 avec un message
précis, au lieu d'échouer au fond du modèle (erreur 500).

- `extra="forbid"` : un champ inconnu (faute de frappe comme `frame_prise`) est refusé ;
- `strict=True` : pas de conversion silencieuse (« 320 » en texte n'est pas un nombre) ;
- bornes alignées sur le formulaire Streamlit et sur des valeurs plausibles.
"""

from pydantic import BaseModel, ConfigDict, Field

STRICT = ConfigDict(extra="forbid", strict=True)


class ClaimData(BaseModel):
    model_config = STRICT

    age: int = Field(ge=0, le=120, description="Âge de l'assuré, en années")
    frame_price: float = Field(ge=0, le=5_000, description="Prix de la monture, en euros")
    lens_price: float = Field(ge=0, le=5_000, description="Prix des verres, en euros")
    dpec_declared: float = Field(ge=0, le=20, description="DPEC déclarée, en dioptries")
    rc_declared: float = Field(ge=0, le=20, description="RC de référence, en dioptries")
    claim_day_of_week: int = Field(ge=0, le=6, description="Jour de la réclamation : 0 = lundi, 6 = dimanche")
    days_since_last_claim: int = Field(ge=0, le=36_500, description="Jours depuis la dernière réclamation")
    provider_claim_count_30d: int = Field(ge=0, le=10_000, description="Réclamations du prestataire sur 30 jours")
    phone_number_valid: int = Field(ge=0, le=1, description="1 si le numéro de téléphone est valide, sinon 0")


class ClaimRequest(BaseModel):
    model_config = STRICT

    claim_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    claim_data: ClaimData
    # borne la taille du texte transmis au LLM
    claim_summary: str = Field(default="", max_length=2_000)
    offline: bool | None = None


class ReportResponse(BaseModel):
    claim_id: str
    report: str
