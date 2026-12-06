import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    StringConstraints,
)

load_dotenv()

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    gemini_api_key: SecretStr = Field(min_length=1)
    gemini_chat_model: NonEmpty
    gemini_embedding_model: NonEmpty
    gemini_timeout_seconds: PositiveFloat = 180

    rag_md_path: Path
    chroma_path: Path
    chroma_collection: NonEmpty
    rag_chunk_size: PositiveInt
    rag_chunk_overlap: int = Field(ge=0)
    rag_embed_batch_size: PositiveInt
    rag_top_k: PositiveInt
    rag_distance_threshold: float = Field(gt=0, le=2, default=0.35)


settings = Settings.model_validate({
    field: os.environ[field.upper()]
    for field in Settings.model_fields
    if field.upper() in os.environ
})
