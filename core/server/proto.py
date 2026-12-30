import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator


class ArtifactDigests(BaseModel):
    model: str = Field(pattern="^[0-9a-f]{64}$")
    feature: str = Field(pattern="^[0-9a-f]{64}$")


class Model(BaseModel):
    target_type: Optional[str] = Field(default=None, pattern="^(item|user)$")
    expected_digests: Optional[ArtifactDigests] = None
    model: str = Field(default="lr.pth")
    dim: int = Field(default=1024)
    type: str = Field(default="lr")
    feature: Optional[str] = Field(
        default=None, description="optional FeatureSpace JSON sidecar"
    )
    factor_dim: Optional[int] = Field(default=None, ge=1, le=256)


class UserItems(BaseModel):
    user_id: str = Field(default="", description="Source user requesting recommendations")
    item_ids: List[str] = Field(
        default_factory=list, description="Candidate item IDs"
    )
    user_ids: List[str] = Field(
        default_factory=list,
        description="Candidate user IDs. Selects the user model when target_type is omitted.",
    )
    candidate_ids: List[str] = Field(
        default_factory=list, description="Generic candidate IDs. A nonempty list takes precedence."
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

    @model_validator(mode="after")
    def resolve_candidates(self):
        """Resolve typed lists once, before choosing the scoring runtime."""
        if self.user_ids and self.item_ids:
            raise ValueError("Provide either user_ids or item_ids")
        if "target_type" not in self.model_fields_set:
            # An empty user-only batch still belongs to the user model.
            user_list_only = "user_ids" in self.model_fields_set and "item_ids" not in self.model_fields_set
            if self.user_ids or (user_list_only and not self.candidate_ids):
                self.target_type = "user"
        elif self.user_ids and self.target_type != "user":
            raise ValueError("user_ids requires target_type=user")
        if not self.candidate_ids:
            # Legacy clients also sent item_ids for explicit user requests.
            self.candidate_ids = self.user_ids or self.item_ids
        return self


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
