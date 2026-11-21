from typing import Literal

from pydantic import BaseModel, ConfigDict

DocType = Literal["markdown", "html", "pdf"]


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    source: str
    doc_type: DocType
    title: str
    heading_path: tuple[str, ...]
    text: str
    ordinal: int
    page: int | None = None
