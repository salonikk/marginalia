import pytest
from pydantic import ValidationError

from marginalia.retrieval.filters import SearchFilters


def test_no_filters_match_everything():
    assert SearchFilters().to_sql() == ("TRUE", {})


def test_doc_types_become_one_bound_list():
    where, params = SearchFilters(doc_types=("pdf", "html")).to_sql()
    assert where == "doc_type = ANY(%(doc_types)s)"
    assert params == {"doc_types": ["pdf", "html"]}


def test_prefix_becomes_a_bound_like_pattern():
    where, params = SearchFilters(source_prefix="notes/training/").to_sql()
    assert where == "source LIKE %(source_pattern)s"
    assert params == {"source_pattern": "notes/training/%"}


def test_both_filters_are_combined_with_and():
    where, _ = SearchFilters(doc_types=("pdf",), source_prefix="papers/").to_sql()
    assert where == "doc_type = ANY(%(doc_types)s) AND source LIKE %(source_pattern)s"


def test_like_wildcards_in_prefix_are_escaped():
    _, params = SearchFilters(source_prefix="notes/100%_done\\/").to_sql()
    assert params["source_pattern"] == "notes/100\\%\\_done\\\\/%"


def test_quotes_in_prefix_stay_in_the_bound_value():
    where, params = SearchFilters(source_prefix="notes/o'brien/").to_sql()
    assert "'" not in where
    assert params["source_pattern"] == "notes/o'brien/%"


@pytest.mark.parametrize("prefix", ["/etc/", "../secrets/", "notes/../../x", ".."])
def test_prefix_outside_the_notes_folder_is_rejected(prefix):
    with pytest.raises(ValidationError, match="inside the notes folder"):
        SearchFilters(source_prefix=prefix)


def test_double_dot_inside_a_folder_name_is_allowed():
    assert SearchFilters(source_prefix="notes/v1..2/").source_prefix == "notes/v1..2/"


def test_prefix_without_trailing_slash_is_treated_as_a_folder():
    assert SearchFilters(source_prefix="notes/training").source_prefix == "notes/training/"


def test_empty_prefix_means_no_folder_filter():
    assert SearchFilters(source_prefix="").to_sql() == ("TRUE", {})


def test_unknown_doc_type_is_rejected():
    with pytest.raises(ValidationError):
        SearchFilters(doc_types=("docx",))


def test_filters_are_immutable():
    filters = SearchFilters()
    with pytest.raises(ValidationError):
        filters.source_prefix = "notes/"
