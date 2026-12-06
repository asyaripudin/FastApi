from typing import Literal

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=5000,
        description="Pertanyaan pengguna"
    )


class Source(BaseModel):
    id: int
    document: str
    excerpt: str


class AnswerResponse(BaseModel):
    answer: str
    confidence_label: Literal["high", "medium", "low"]
    reason_code: Literal["answered", "no_relevant_context"]
    sources: list[Source]