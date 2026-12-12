from typing import Literal, Optional
from pydantic import BaseModel, Field

VerificationLabel = Literal["Supported", "Contradicted", "Not Found"]

class VerificationResult(BaseModel):
    label: VerificationLabel
    justification: str = Field(min_length=1)
    evidence_quote: Optional[str] = None