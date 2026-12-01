"""
Strict API contract: a malformed claim is rejected with a 422 and a precise
message, instead of failing deep inside the model (500 error).

- `extra="forbid"`: an unknown field (a typo such as `frame_prise`) is rejected;
- `strict=True`: no silent conversion ("320" as text is not a number);
- bounds aligned with the Streamlit form and with plausible values.
"""

from pydantic import BaseModel, ConfigDict, Field

STRICT = ConfigDict(extra="forbid", strict=True)


class ClaimData(BaseModel):
    model_config = STRICT

    age: int = Field(ge=0, le=120, description="Policyholder age, in years")
    frame_price: float = Field(ge=0, le=5_000, description="Frame price, in euros")
    lens_price: float = Field(ge=0, le=5_000, description="Lens price, in euros")
    dpec_declared: float = Field(ge=0, le=20, description="Declared DPEC, in dioptres")
    rc_declared: float = Field(ge=0, le=20, description="Reference RC, in dioptres")
    claim_day_of_week: int = Field(ge=0, le=6, description="Claim day: 0 = Monday, 6 = Sunday")
    days_since_last_claim: int = Field(ge=0, le=36_500, description="Days since the last claim")
    provider_claim_count_30d: int = Field(ge=0, le=10_000, description="Provider claims over 30 days")
    phone_number_valid: int = Field(ge=0, le=1, description="1 if the phone number is valid, otherwise 0")


class ClaimRequest(BaseModel):
    model_config = STRICT

    claim_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    claim_data: ClaimData
    # bounds the size of the text sent to the LLM
    claim_summary: str = Field(default="", max_length=2_000)
    offline: bool | None = None


class ReportResponse(BaseModel):
    claim_id: str
    report: str
