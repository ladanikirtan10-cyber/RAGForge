"""Identifying uploaded files by content, not only by name."""

import zipfile

import pytest

from rag_engine.ingestion.errors import (
    ContentMismatchError,
    EmptyDocumentError,
    FileTooLargeError,
    SourceFileError,
    UnsupportedFormatError,
)
from rag_engine.ingestion.files import check_file, detect_format, safe_filename, sha256_of
from rag_engine.ingestion.models import DocumentFormat
from tests.builders import OLE_MAGIC, write_docx, write_pdf


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\notes.txt", "notes.txt"),
        ("/abs/path/data.csv", "data.csv"),
        ("bad\x00na\nme.txt", "badname.txt"),
        ("r\u00e9sum\u00e9 (final).docx", "r\u00e9sum\u00e9 (final).docx"),
    ],
)
def test_safe_filename_keeps_only_the_last_component(raw, expected):
    assert safe_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", ".", "dir/", "a\\..", "\x00"])
def test_safe_filename_rejects_names_that_name_nothing(raw):
    with pytest.raises(SourceFileError):
        safe_filename(raw)


def test_detects_every_supported_format(tmp_path):
    text = tmp_path / "a.txt"
    text.write_text("hello")
    table = tmp_path / "a.csv"
    table.write_text("x,y\n1,2")
    pdf = write_pdf(tmp_path / "a.pdf", [["hello"]])
    docx = write_docx(tmp_path / "a.docx", "hello")

    assert detect_format(text, "a.txt") is DocumentFormat.TXT
    assert detect_format(table, "a.csv") is DocumentFormat.CSV
    assert detect_format(pdf, "A.PDF") is DocumentFormat.PDF
    assert detect_format(docx, "a.docx") is DocumentFormat.DOCX


def test_uses_the_given_name_rather_than_the_stored_one(tmp_path):
    stored = tmp_path / "3f2a9c"
    stored.write_text("hello")
    assert detect_format(stored, "notes.txt") is DocumentFormat.TXT


@pytest.mark.parametrize("name", ["a.exe", "a.md", "noextension", "a.pdf.html"])
def test_rejects_unsupported_extensions(tmp_path, name):
    path = tmp_path / "file"
    path.write_text("hello")
    with pytest.raises(UnsupportedFormatError):
        detect_format(path, name)


def test_legacy_word_files_get_a_specific_explanation(tmp_path):
    path = tmp_path / "a.docx"
    path.write_bytes(OLE_MAGIC + b"\x00" * 100)
    with pytest.raises(ContentMismatchError, match="password-protected or a legacy"):
        detect_format(path, "a.docx")


def test_rejects_content_that_contradicts_the_extension(tmp_path):
    pdf = write_pdf(tmp_path / "a.pdf", [["hello"]])
    zipped = tmp_path / "a.zip"
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.writestr("x", "y")
    binary = tmp_path / "binary"
    binary.write_bytes(b"MZ\x90\x00\x03\x00\x00\x00")

    for path, claimed in [
        (pdf, "a.txt"),
        (pdf, "a.docx"),
        (zipped, "a.pdf"),
        (zipped, "a.csv"),
        (binary, "a.txt"),
    ]:
        with pytest.raises(ContentMismatchError):
            detect_format(path, claimed)


def test_pdf_header_may_follow_leading_junk(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"\r\nHTTP junk\r\n%PDF-1.7\n")
    assert detect_format(path, "a.pdf") is DocumentFormat.PDF


def test_utf16_text_is_not_mistaken_for_binary(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes("hello".encode("utf-16"))
    assert detect_format(path, "a.txt") is DocumentFormat.TXT


def test_check_file_returns_the_size(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"12345")
    assert check_file(path, max_bytes=5) == 5


def test_check_file_rejects_what_cannot_be_ingested(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.touch()
    large = tmp_path / "large.txt"
    large.write_bytes(b"123456")

    with pytest.raises(SourceFileError):
        check_file(tmp_path / "missing.txt", max_bytes=5)
    with pytest.raises(SourceFileError):
        check_file(tmp_path, max_bytes=5)
    with pytest.raises(EmptyDocumentError):
        check_file(empty, max_bytes=5)
    with pytest.raises(FileTooLargeError):
        check_file(large, max_bytes=5)


def test_sha256_matches_the_published_test_vector(tmp_path):
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    assert sha256_of(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
