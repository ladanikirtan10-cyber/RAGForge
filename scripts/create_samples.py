"""Create a small set of sample documents about a fictional company in ``samples/``.

The set covers every supported format and includes files that must be rejected, so ingestion
can be tried without hunting for documents. Needs the development requirements.
"""

import csv
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

TARGET = Path(__file__).resolve().parents[1] / "samples"

HANDBOOK = [
    (
        "Remote work",
        "Employees of Northwind Robotics may work remotely up to three days per week. Remote days "
        "are agreed with the team lead and recorded in the staff calendar before the week starts.",
        "Equipment for a home office is reimbursed up to 600 euros every three years. Receipts "
        "must be submitted within 60 days of purchase.",
    ),
    (
        "Travel",
        "Train travel is preferred for journeys under six hours. Flights need approval from the "
        "department head at least 14 days before departure.",
        "The daily meal allowance is 45 euros within the country and 60 euros abroad.",
    ),
    (
        "Information security",
        "Security incidents are reported to the on-call engineer within one hour of discovery. The "
        "incident code format is SEC followed by the year and a sequence number, such as "
        "SEC-2024-017.",
        "Laptops are encrypted and locked whenever they are left unattended.",
    ),
]


def create_pdf(path: Path) -> None:
    """Write a three-page handbook."""
    styles = getSampleStyleSheet()
    story: list[Flowable] = []
    for number, (heading, *paragraphs) in enumerate(HANDBOOK):
        if number:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["Heading1"]))
        for paragraph in paragraphs:
            story += [Paragraph(paragraph, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(
        str(path), pagesize=A4, title="Employee Handbook", author="Northwind Robotics"
    ).build(story)


def create_docx(path: Path) -> None:
    """Write a maintenance guide with a table."""
    document = Document()
    document.core_properties.title = "NR-7 Maintenance Guide"
    document.core_properties.author = "Service Team"
    document.add_heading("NR-7 maintenance", level=1)
    document.add_paragraph("The NR-7 arm needs lubrication every 500 operating hours.")
    table = document.add_table(rows=1, cols=3)
    rows = [
        ("Error code", "Meaning", "Action"),
        ("E-104", "Joint overheating", "Stop the arm and let it cool for 20 minutes"),
        ("E-221", "Encoder mismatch", "Run the calibration routine"),
    ]
    for index, values in enumerate(rows):
        cells = table.rows[0].cells if index == 0 else table.add_row().cells
        for cell, value in zip(cells, values, strict=True):
            cell.text = value
    document.add_paragraph("Contact the service team if an error returns after a restart.")
    document.save(str(path))


def create_csv(path: Path) -> None:
    """Write a parts list."""
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(
            [
                ("part_number", "name", "stock", "supplier"),
                ("NR7-GRP-02", "Gripper, soft", "14", "Helio Parts"),
                ("NR7-ENC-11", "Rotary encoder", "3", "Meridian Sensors"),
                ("NR7-LUB-05", "Joint lubricant 250 ml", "52", "Helio Parts"),
            ]
        )


def main() -> None:
    """Create every sample, replacing earlier copies."""
    TARGET.mkdir(exist_ok=True)
    create_pdf(TARGET / "employee_handbook.pdf")
    create_docx(TARGET / "nr7_maintenance.docx")
    create_csv(TARGET / "parts.csv")
    notes = (
        "Release notes 4.2\n\n"
        "The path planner now avoids singularities near joint five.\n"
        "Firmware older than 3.8 must be updated first.\n"
    )
    (TARGET / "release_notes.txt").write_text(notes, encoding="utf-8")
    (TARGET / "release_notes_copy.txt").write_text(notes, encoding="utf-8")
    (TARGET / "not_really_a.pdf").write_text("This is plain text.", encoding="utf-8")
    print(f"Created {len(list(TARGET.iterdir()))} files in {TARGET}")


if __name__ == "__main__":
    main()
