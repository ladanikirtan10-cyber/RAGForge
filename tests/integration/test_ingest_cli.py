"""The command-line tool, run as a user runs it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run(*arguments, **env):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ingest.py"), *map(str, arguments)],
        capture_output=True,
        encoding="utf-8",
        env={"PATH": "/usr/bin", **env},
        check=False,
    )


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "b.txt").write_text("hello world")
    (tmp_path / "a.csv").write_text("name\nAda\n")
    (tmp_path / "ignored.md").write_text("not supported")
    return tmp_path


def test_json_output_describes_each_document(folder):
    result = run(folder, "--json")
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(r["filename"], r["status"], r["format"]) for r in records] == [
        ("a.csv", "completed", "csv"),
        ("b.txt", "completed", "txt"),
    ]
    assert records[1]["characters"] == 11
    assert records[1]["words"] == 2
    assert "text" not in records[1]


def test_reports_failures_and_exits_nonzero(folder):
    (folder / "bad.pdf").write_text("nope")
    result = run(folder / "b.txt", folder / "bad.pdf", "--json")
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["status"] for r in records] == ["completed", "failed"]
    assert records[1]["error_code"] == "content_mismatch"
    assert result.returncode == 1


def test_can_print_the_extracted_text(folder):
    result = run(folder / "b.txt", "--show-text")
    assert "b.txt" in result.stdout
    assert "hello world" in result.stdout


def test_honours_limits_from_the_environment(folder):
    (folder / "big.txt").write_text("x" * 1_100_000)
    result = run(folder / "big.txt", "--json", RAGFORGE_MAX_FILE_MB="1")
    assert json.loads(result.stdout)["error_code"] == "file_too_large"


def test_explains_bad_configuration_and_empty_folders(tmp_path):
    bad = run(tmp_path, RAGFORGE_MAX_FILE_MB="lots")
    assert bad.returncode == 2
    assert "RAGFORGE_MAX_FILE_MB" in bad.stderr
    assert "Traceback" not in bad.stderr
    empty = run(tmp_path)
    assert empty.returncode == 2
    assert "No supported files" in empty.stderr
