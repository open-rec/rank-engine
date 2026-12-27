import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, FiniteFloat, field_validator


class Model(BaseModel):
    model: str = Field(default="lr.pth")
    dim: int = Field(default=1024)
    type: str = Field(default="lr")
    feature: Optional[str] = Field(
        default=None, description="optional FeatureSpace JSON sidecar"
    )
    factor_dim: Optional[int] = Field(default=None, ge=1, le=256)


class UserItems(BaseModel):
    user_id: str = Field(default="", description="user id")
    item_ids: List[str] = Field(
        default_factory=list, description="user score items"
    )
    candidate_ids: List[str] = Field(
        default_factory=list, description="generic score candidates"
    )
    target_type: str = Field(default="item", pattern="^(item|user)$")
    session_id: str = Field(default="", description="current session id")
    context: Dict[str, Any] = Field(default_factory=dict)
    candidate_contexts: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_session_id(cls, value):
        # Older Java callers serialize an absent optional session as JSON null.
        return "" if value is None else value


class ScoreResponse(BaseModel):
    """Typed success payload so FastAPI serializes the score map in one pass."""

    code: int
    status: str
    data: Dict[str, FiniteFloat]
    message: str


class ReResponse:
    def __init__(self, code=0, status="success", data=None, message=""):
        self.code = code
        self.status = status
        self.data = data
        self.message = message

    def to_dict(self):
        return self.__dict__

    def to_json(self):
        return json.dumps(self.to_dict())
