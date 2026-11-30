from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    f0: float = Field(..., description="Anonymized feature 1")
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float


class UpliftResponse(BaseModel):
    predicted_uplift: float
    recommended_action: str
    model_version: str
    policy_threshold: float | None = None