"""Builds real documents for tests, using libraries the parsers do not share."""

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")


def write_pdf(
    path: Path,
    pages: Sequence[Sequence[str]],
    *,
    title: str | None = None,
    author: str | None = None,
    encrypt: object = None,
) -> Path:
    """Write a PDF with one page per item of ``pages``, each a list of lines."""
    canvas = Canvas(str(path), pagesize=A4, encrypt=encrypt)
    if title:
        canvas.setTitle(title)
    if author:
        canvas.setAuthor(author)
    for lines in pages:
        for number, line in enumerate(lines):
            canvas.drawString(72, 770 - 16 * number, line)
        canvas.showPage()
    canvas.save()
    return path


def write_scanned_pdf(path: Path) -> Path:
    """Write a PDF whose only page is a picture, as a scanner would produce."""
    from PIL import Image

    canvas = Canvas(str(path), pagesize=A4)
    canvas.drawImage(ImageReader(Image.new("RGB", (40, 40), "grey")), 72, 600)
    canvas.showPage()
    canvas.save()
    return path


def write_docx(path: Path, *paragraphs: str) -> Path:
    """Write a DOCX with the given paragraphs."""
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    document.save(str(path))
    return path


def rewrite_docx_xml(path: Path, old: str, new: str) -> Path:
    """Replace text inside word/document.xml, for markup python-docx cannot author."""
    with zipfile.ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    body = members["word/document.xml"].decode()
    assert old in body, f"{old!r} is not in the document XML"
    members["word/document.xml"] = body.replace(old, new).encode()
    _write_zip(path, members)
    return path


def drop_docx_core_properties(path: Path) -> Path:
    """Remove the optional core-properties part and the relationship pointing at it."""
    import re

    with zipfile.ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    del members["docProps/core.xml"]
    relationships = members["_rels/.rels"].decode()
    members["_rels/.rels"] = re.sub(
        r"<Relationship [^>]*core-properties[^>]*/>", "", relationships
    ).encode()
    _write_zip(path, members)
    return path


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for name, data in members.items():
            target.writestr(name, data)
    path.write_bytes(buffer.getvalue())
