import pytest

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError, FileTooLargeError
from rag_engine.ingestion.parsers.text_parser import parse_text

CONFIG = IngestionConfig()


@pytest.mark.parametrize(
    ("data", "encoding"),
    [
        ("na\u00efve \u20ac5".encode(), "utf-8"),
        ("na\u00efve \u20ac5".encode("utf-8-sig"), "utf-8-sig"),
        ("na\u00efve \u20ac5".encode("utf-16"), "utf-16"),
        ("na\u00efve \u20ac5".encode("utf-32"), "utf-32"),
    ],
)
def test_decodes_unicode_encodings_exactly(tmp_path, data, encoding):
    path = tmp_path / "a.txt"
    path.write_bytes(data)
    raw = parse_text(path, CONFIG)
    assert [segment.text for segment in raw.segments] == ["na\u00efve \u20ac5"]
    assert raw.segments[0].page_number is None
    assert raw.metadata.attributes["encoding"] == encoding
    assert raw.warnings == []


def test_falls_back_to_windows_1252_and_says_so(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes("na\u00efve \u20ac5".encode("cp1252"))
    raw = parse_text(path, CONFIG)
    assert raw.segments[0].text == "na\u00efve \u20ac5"
    assert "Windows-1252" in raw.warnings[0]


@pytest.mark.parametrize("data", [b"abc\x81\xff", b"\xff\xfea"])
def test_undecodable_text_is_corrupt(tmp_path, data):
    path = tmp_path / "a.txt"
    path.write_bytes(data)
    with pytest.raises(CorruptDocumentError):
        parse_text(path, CONFIG)


def test_enforces_the_character_limit(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("12345")
    assert parse_text(path, IngestionConfig(max_characters=5)).segments[0].text == "12345"
    with pytest.raises(FileTooLargeError):
        parse_text(path, IngestionConfig(max_characters=4))
