import pytest

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError, FileTooLargeError
from rag_engine.ingestion.parsers.csv_parser import parse_csv

CONFIG = IngestionConfig()


def parse(tmp_path, content, config=CONFIG):
    path = tmp_path / "a.csv"
    path.write_bytes(content.encode())
    return parse_csv(path, config)


def test_each_row_carries_its_column_names(tmp_path):
    raw = parse(tmp_path, "name,role\nAda,Engineer\nGrace,Admiral\n")
    assert raw.segments[0].text == "name: Ada | role: Engineer\nname: Grace | role: Admiral"
    assert raw.metadata.attributes["columns"] == ["name", "role"]
    assert raw.metadata.attributes["row_count"] == 2


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_detects_the_delimiter(tmp_path, delimiter):
    content = f"a{delimiter}b\n1{delimiter}2\n3{delimiter}4\n"
    assert parse(tmp_path, content).segments[0].text == "a: 1 | b: 2\na: 3 | b: 4"


def test_delimiter_detection_ignores_commas_inside_other_fields(tmp_path):
    content = "name;price\nTea, green;1,50\nTea, black;2,50\nWater;0,50\n"
    assert parse(tmp_path, content).segments[0].text.splitlines()[0] == (
        "name: Tea, green | price: 1,50"
    )


def test_single_column_files_are_read_as_one_column(tmp_path):
    assert parse(tmp_path, "note\nhello\nworld\n").segments[0].text == "note: hello\nnote: world"


def test_quoted_fields_may_hold_delimiters_quotes_and_newlines(tmp_path):
    raw = parse(tmp_path, 'a,b\n"x, ""y""","line one\nline two"\n')
    assert raw.segments[0].text == 'a: x, "y" | b: line one line two'


def test_irregular_rows_lose_no_data(tmp_path):
    raw = parse(tmp_path, "a,,a\n1,2,3,4\n5\n,,\n\n6,,7\n")
    assert raw.segments[0].text.splitlines() == [
        "a: 1 | column 2: 2 | a: 3 | column 4: 4",
        "a: 5",
        "a: 6 | a: 7",
    ]
    assert raw.metadata.attributes["row_count"] == 3


def test_header_without_rows_has_no_text(tmp_path):
    assert parse(tmp_path, "a,b\n").segments == []


def test_oversized_field_is_reported_as_corrupt(tmp_path):
    with pytest.raises(CorruptDocumentError):
        parse(tmp_path, 'a,b\n"' + "x" * 200_000 + '",2\n')


def test_limits_the_expanded_text_not_just_the_file(tmp_path):
    header = "h" * 1000
    with pytest.raises(FileTooLargeError):
        parse(tmp_path, header + "\n" + "1\n" * 1000, IngestionConfig(max_characters=100_000))
