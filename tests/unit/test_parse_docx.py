import zipfile
from datetime import UTC, datetime

import pytest
from docx import Document

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import CorruptDocumentError, FileTooLargeError
from rag_engine.ingestion.parsers.docx_parser import parse_docx
from tests.builders import drop_docx_core_properties, rewrite_docx_xml, write_docx

CONFIG = IngestionConfig()


def text_of(path):
    [segment] = parse_docx(path, CONFIG).segments
    assert segment.page_number is None
    return segment.text


def test_keeps_paragraphs_and_tables_in_document_order(tmp_path):
    document = Document()
    document.add_heading("Report", level=1)
    document.add_paragraph("Before the table.")
    table = document.add_table(rows=2, cols=2)
    for cell, value in zip(
        (cell for row in table.rows for cell in row.cells),
        ["City", "Pop", "Oslo", "709k"],
        strict=True,
    ):
        cell.text = value
    document.add_paragraph("After the table.")
    document.save(str(tmp_path / "a.docx"))

    assert text_of(tmp_path / "a.docx") == (
        "Report\n\nBefore the table.\n\nCity | Pop\nOslo | 709k\n\nAfter the table."
    )


def test_merged_cells_are_read_once(tmp_path):
    document = Document()
    table = document.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "wide"
    table.cell(0, 2).text = "narrow"
    document.save(str(tmp_path / "a.docx"))
    assert text_of(tmp_path / "a.docx") == "wide | narrow"


def test_reads_nested_tables(tmp_path):
    document = Document()
    outer = document.add_table(rows=1, cols=1)
    outer.cell(0, 0).text = "outer"
    outer.cell(0, 0).add_table(rows=1, cols=1).cell(0, 0).text = "inner"
    document.save(str(tmp_path / "a.docx"))
    assert text_of(tmp_path / "a.docx") == "outer inner"


def test_reads_the_accepted_version_of_tracked_changes(tmp_path):
    path = write_docx(tmp_path / "a.docx", "The limit is TEN days.")
    rewrite_docx_xml(
        path,
        "<w:r><w:t>The limit is TEN days.</w:t></w:r>",
        '<w:r><w:t xml:space="preserve">The limit is </w:t></w:r>'
        '<w:del w:id="1" w:author="x"><w:r><w:delText>five</w:delText></w:r></w:del>'
        '<w:moveFrom w:id="3" w:author="x"><w:r><w:t>moved</w:t></w:r></w:moveFrom>'
        '<w:ins w:id="2" w:author="x"><w:r><w:t>TEN</w:t></w:r></w:ins>'
        '<w:r><w:t xml:space="preserve"> days.</w:t></w:r>',
    )
    assert text_of(path) == "The limit is TEN days."


def test_reads_content_controls_and_hyperlinks(tmp_path):
    path = write_docx(tmp_path / "a.docx", "FIRST", "SECOND")
    rewrite_docx_xml(
        path,
        "<w:p><w:r><w:t>FIRST</w:t></w:r></w:p>",
        "<w:sdt><w:sdtPr/><w:sdtContent><w:p><w:hyperlink><w:r><w:t>FIRST</w:t></w:r>"
        "</w:hyperlink></w:p></w:sdtContent></w:sdt>",
    )
    assert text_of(path) == "FIRST\n\nSECOND"


def test_tabs_breaks_and_special_hyphens(tmp_path):
    path = write_docx(tmp_path / "a.docx", "MARK")
    rewrite_docx_xml(
        path,
        "<w:p><w:r><w:t>MARK</w:t></w:r></w:p>",
        '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>'
        "<w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t><w:noBreakHyphen/><w:t>d</w:t>"
        "</w:r></w:p>",
    )
    assert text_of(path) == "a\tb\nc-d"


def test_text_boxes_are_read_once_despite_their_fallback_copy(tmp_path):
    path = write_docx(tmp_path / "a.docx", "MARK")
    box = "<w:txbxContent><w:p><w:r><w:t>boxed</w:t></w:r></w:p></w:txbxContent>"
    rewrite_docx_xml(
        path,
        "<w:r><w:t>MARK</w:t></w:r>",
        '<w:r><mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/'
        'markup-compatibility/2006"><mc:Choice Requires="wps">' + box + "</mc:Choice>"
        "<mc:Fallback>" + box + "</mc:Fallback></mc:AlternateContent></w:r>"
        "<w:r><w:t>body</w:t></w:r>",
    )
    assert text_of(path).split() == ["boxed", "body"]


def test_reads_core_properties(tmp_path):
    document = Document()
    document.add_paragraph("x")
    document.core_properties.title = "Plan"
    document.core_properties.author = "Ada"
    document.core_properties.created = datetime(2024, 5, 1, 12, tzinfo=UTC)
    document.save(str(tmp_path / "a.docx"))
    metadata = parse_docx(tmp_path / "a.docx", CONFIG).metadata
    assert (metadata.title, metadata.author) == ("Plan", "Ada")
    assert metadata.created_at == datetime(2024, 5, 1, 12, tzinfo=UTC)
    assert metadata.page_count is None


def test_absent_core_properties_are_not_replaced_by_library_defaults(tmp_path):
    path = drop_docx_core_properties(write_docx(tmp_path / "a.docx", "x"))
    metadata = parse_docx(path, CONFIG).metadata
    assert metadata.title is None
    assert metadata.modified_at is None


def test_empty_document_has_no_segments(tmp_path):
    assert parse_docx(write_docx(tmp_path / "a.docx", "", "  "), CONFIG).segments == []


def test_broken_packages_are_corrupt(tmp_path):
    truncated = write_docx(tmp_path / "truncated.docx", "x")
    truncated.write_bytes(truncated.read_bytes()[:2000])
    not_word = tmp_path / "zip.docx"
    with zipfile.ZipFile(not_word, "w") as archive:
        archive.writestr("hello.txt", "x")
    bad_xml = rewrite_docx_xml(write_docx(tmp_path / "xml.docx", "x"), "</w:body>", "")

    for path in (truncated, not_word, bad_xml):
        with pytest.raises(CorruptDocumentError):
            parse_docx(path, CONFIG)


def test_refuses_a_zip_bomb_before_unpacking_it(tmp_path):
    path = write_docx(tmp_path / "a.docx", "x")
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/media/zeros.bin", b"\0" * 5_000_000)
    assert path.stat().st_size < 100_000
    with pytest.raises(FileTooLargeError):
        parse_docx(path, IngestionConfig(max_expanded_bytes=4_000_000))


def test_enforces_the_character_limit(tmp_path):
    path = write_docx(tmp_path / "a.docx", *["word"] * 100)
    with pytest.raises(FileTooLargeError):
        parse_docx(path, IngestionConfig(max_characters=50))
