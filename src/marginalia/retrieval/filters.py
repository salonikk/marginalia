from pydantic import BaseModel, ConfigDict, field_validator

from marginalia.models import DocType


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SearchFilters(BaseModel):
    """Narrows a search to document types and a folder. Empty means no filter."""

    model_config = ConfigDict(frozen=True)
    doc_types: tuple[DocType, ...] = ()
    source_prefix: str | None = None

    @field_validator("source_prefix")
    @classmethod
    def _inside_notes_folder(cls, prefix: str | None) -> str | None:
        if not prefix:
            return None
        if prefix.startswith("/") or ".." in prefix.split("/"):
            raise ValueError("must be a folder path inside the notes folder, like notes/training/")
        # A folder, so notes/training never matches notes/training-old.
        return prefix if prefix.endswith("/") else prefix + "/"

    def to_sql(self) -> tuple[str, dict]:
        """A WHERE condition with named placeholders, and the values to bind to them."""
        conditions, params = [], {}
        if self.doc_types:
            conditions.append("doc_type = ANY(%(doc_types)s)")
            params["doc_types"] = list(self.doc_types)
        if self.source_prefix:
            conditions.append("source LIKE %(source_pattern)s")
            params["source_pattern"] = _escape_like(self.source_prefix) + "%"
        return " AND ".join(conditions) or "TRUE", params
