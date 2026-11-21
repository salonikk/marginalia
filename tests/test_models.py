import pytest
from pydantic import ValidationError

from marginalia.models import Chunk


def valid_chunk() -> Chunk:
    return Chunk(
        id="123",
        source="test",
        doc_type="markdown",
        title="Test Title",
        heading_path=("Chapter 1",),
        text="Test Text",
        ordinal=1,
    )


def test_chunk_validation():
    chunk = valid_chunk()
    assert chunk.page is None


def test_validation_error_on_missing_doc_type():
    with pytest.raises(ValidationError):
        Chunk(
            id="123",
            source="test",
            doc_type="Word",
            title="Test Title",
            heading_path=("Chapter 1",),
            text="Test Text",
            ordinal=1,
        )


def test_validation_error_on_changing_fields_after_initialization():
    chunk = valid_chunk()
    with pytest.raises(ValidationError):
        chunk.text = "new"
