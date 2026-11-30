from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator


# Validated with context={"chunks": {chunk id: Chunk}}: the chunk id must be one of the
# retrieved chunks, and the quote must appear in its text after collapsing whitespace runs.
class Citation(BaseModel):
    chunk_id: str
    quote: str = Field(min_length=10)

    @field_validator("chunk_id")
    @classmethod
    def _retrieved(cls, value: str, info: ValidationInfo) -> str:
        # check if chunk id is in retrieved chunks
        # Without a context no chunk was retrieved, so every id is rejected.
        if value not in (info.context or {}).get("chunks", {}):
            raise ValueError(f"id {value} not in retrieved chunks")
        else:
            return value

    @field_validator("quote")
    @classmethod
    def _quoted(cls, value: str, info: ValidationInfo) -> str:
        # check if quote is in the chunk
        chunk_id = info.data.get("chunk_id")
        if not chunk_id:
            return value
        quote = " ".join(value.split())
        # min_length counts raw characters, so check again after collapsing whitespace.
        if len(quote) < 10:
            raise ValueError("quote must be at least 10 characters, not counting extra spaces")
        chunk_text = " ".join((info.context["chunks"][chunk_id].text).split())
        if quote not in chunk_text:
            raise ValueError(f"quote {value} is missing from chunk id {chunk_id}")
        else:
            return quote


class Answer(BaseModel):
    """An answer to the question. "answered" needs at least one citation, "not_found" none."""

    status: Literal["answered", "not_found"]
    answer: str = Field(min_length=1)
    citations: list[Citation]

    @model_validator(mode="after")
    def _status_matches_citations(self) -> "Answer":
        if self.status == "answered" and not self.citations:
            raise ValueError("Status is incorrectly set to answered without any citations")
        if self.status == "not_found" and len(self.citations) > 0:
            raise ValueError(
                "Status is incorrectly set to not_found since there are existing citations"
            )
        return self
