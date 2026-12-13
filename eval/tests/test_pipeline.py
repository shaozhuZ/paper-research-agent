import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from add_papers import file_name, read_manifest  # noqa: E402


def test_manifest_skips_comments_and_checks_rows(tmp_path):
    f = tmp_path / "papers.csv"
    f.write_text("# a comment\narxiv_id,domain\n2309.06180,AI\n\n2401.00001v2,Security\n", encoding="utf-8")
    assert read_manifest(f) == [{"arxiv_id": "2309.06180", "domain": "AI"},
                                {"arxiv_id": "2401.00001v2", "domain": "Security"}]


@pytest.mark.parametrize("row", ["vllm-paper,AI", "2309.06180,Biology"])
def test_manifest_rejects_bad_rows(tmp_path, row):
    f = tmp_path / "papers.csv"
    f.write_text(f"arxiv_id,domain\n{row}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        read_manifest(f)


def test_file_name_is_readable_and_keeps_the_id():
    name = file_name("2309.06180", "Efficient Memory Management for Large Language Model Serving with PagedAttention")
    assert name.endswith("[2309.06180].pdf")
    assert name.startswith("Efficient Memory Management")
    assert "/" not in file_name("1234.5678", "Input/Output: a study")


def test_merge_continues_ids_and_marks_unreviewed(tmp_path):
    into, new = tmp_path / "auto.jsonl", tmp_path / "new.jsonl"
    into.write_text(json.dumps({"id": "a007", "question": "old"}) + "\n", encoding="utf-8")
    new.write_text("".join(json.dumps({"id": f"tmp{i:03d}", "question": f"q{i}"}) + "\n" for i in (1, 2)),
                   encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "eval" / "merge_auto_questions.py"), "--new", str(new),
                    "--into", str(into), "--source", "abc1234"], check=True)
    rows = [json.loads(l) for l in into.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["a007", "a008", "a009"]
    assert rows[1]["reviewed"] is False and rows[1]["added_in"] == "abc1234"
