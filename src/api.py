"""FastAPI scoring service for Credora loan applications.

Run:   uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.risk_score import score_new_applicant

app = FastAPI(
    title="Credora Credit Risk Scoring API",
    description="Decision-support risk scoring API (0-100 score, risk band, top drivers). Never auto-rejects.",
    version="1.0.0",
)


class ApplicantRequest(BaseModel):
    annual_income: float = Field(..., gt=0, description="Annual income in INR")
    credit_score: int = Field(..., ge=300, le=900, description="Bureau credit score (300-900)")
    credit_utilization_ratio: float = Field(..., ge=0.0, le=1.0, description="Credit utilization (0-1)")
    num_late_payments_30d: int = Field(0, ge=0, description="30-day late payments count")
    num_late_payments_90d: int = Field(0, ge=0, description="90-day late payments count")
    num_defaults_prior: int = Field(0, ge=0, description="Prior defaults count")
    loan_type: Literal["Auto", "Business", "Education", "Gold", "Home", "Personal"] = "Personal"
    requested_amount: float = Field(..., gt=0, description="Requested loan amount in INR")
    loan_term_months: int = Field(..., gt=0, le=360, description="Loan term in months")
    existing_emi: float = Field(0.0, ge=0.0, description="Existing monthly EMI in INR")
    employment_type: Literal["Business Owner", "Retired", "Salaried", "Self-Employed", "Unemployed"] = "Salaried"
    education: Literal["Diploma", "Graduate", "High School", "Post Graduate", "Professional Degree"] = "Graduate"
    residence_type: Literal["Family Owned", "Mortgaged", "Owned", "Rented"] = "Owned"
    interest_rate: float | None = Field(None, gt=0, le=60, description="Optional interest rate (%)")
    collateral_flag: int | None = Field(None, ge=0, le=1, description="Optional collateral flag (0 or 1)")


class ScoreResponse(BaseModel):
    score: int
    band: str
    p_default: float
    drivers: list[str]
    recommendation: str
    computed_features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score_endpoint(payload: ApplicantRequest):
    data = payload.model_dump(exclude_none=True)
    return score_new_applicant(data)
