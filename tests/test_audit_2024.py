import json
import re
from pathlib import Path

import pytest

from bankmkt import audit_2024
from bankmkt.cli import main

ARCHIVE = Path(__file__).parents[1] / "notebooks" / "archive"


def test_audit_reads_the_real_notebooks():
    evidence = " ".join(f.evidence for f in audit_2024.run_audit(ARCHIVE))

    assert "42 rows" in evidence and "21 ads" in evidence
    assert "397,581 installs" in evidence
    assert "161,595 to 161,611" in evidence


def test_committed_report_is_up_to_date(tmp_path):
    output = tmp_path / "audit.md"
    main(["audit-2024", "--notebooks", str(ARCHIVE), "--output", str(output)])

    committed = ARCHIVE.parents[1] / "reports" / "audit_2024.md"
    assert output.read_text(encoding="utf-8") == committed.read_text(encoding="utf-8")


def test_missing_output_is_an_error_not_a_silent_pass(tmp_path):
    notebook = tmp_path / "telegram.ipynb"
    notebook.write_text(json.dumps({"cells": []}))

    with pytest.raises(ValueError, match="Expected output not found"):
        audit_2024.check_subscribers(tmp_path)


def test_archive_holds_no_reviewer_names_or_password():
    for notebook in ARCHIVE.glob("*.ipynb"):
        text = notebook.read_text(encoding="utf-8")
        assert "play-lh.googleusercontent.com" not in text
        assert re.search(r"password'?\s*[:=]\s*'", text) is None
