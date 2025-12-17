# app/models/ask.py
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    text: str = Field(..., min_length=1, description="User question text")
