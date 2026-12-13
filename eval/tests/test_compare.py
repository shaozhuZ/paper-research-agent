import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import compare, mcnemar_p  # noqa: E402


def row(i, correctness=2, faithful=True, answered=True):
    return {"id": f"q{i:03d}", "correctness": correctness, "faithful": faithful,
            "answered": answered, "latency_s": 3.0}


def runs(base_rows, cand_rows):
    return {r["id"]: r for r in base_rows}, {r["id"]: r for r in cand_rows}


def test_mcnemar_matches_known_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    # 12 vs 1 discordant pairs: the held-out faithfulness comparison in the README
    assert mcnemar_p(1, 12) == pytest.approx(0.0034, abs=1e-4)
    assert mcnemar_p(0, 6) == pytest.approx(0.03125)


def test_identical_runs_pass():
    rows = [row(i) for i in range(30)]
    regressed, report = compare(*runs(rows, rows), alpha=0.05)
    assert not regressed
    assert "no regression" in report


def test_a_couple_of_flips_is_noise():
    base = [row(i) for i in range(30)]
    cand = [row(i, correctness=1) if i < 2 else row(i) for i in range(30)]
    regressed, _ = compare(*runs(base, cand), alpha=0.05)
    assert not regressed


def test_many_lost_questions_fail():
    base = [row(i) for i in range(30)]
    cand = [row(i, correctness=1) if i < 8 else row(i) for i in range(30)]
    regressed, report = compare(*runs(base, cand), alpha=0.05)
    assert regressed
    assert "correct-and-faithful dropped" in report


def test_new_unfaithful_answers_fail_even_when_correct():
    base = [row(i) for i in range(30)]
    cand = [row(i, faithful=False) if i < 7 else row(i) for i in range(30)]
    regressed, report = compare(*runs(base, cand), alpha=0.05)
    assert regressed
    assert "more unfaithful" in report


def test_broken_service_fails_on_unanswered():
    base = [row(i) for i in range(30)]
    cand = [row(i, correctness=0, faithful=None, answered=False) if i < 6 else row(i) for i in range(30)]
    regressed, report = compare(*runs(base, cand), alpha=0.05)
    assert regressed
    assert "unanswered" in report


def test_only_shared_questions_are_compared():
    base = [row(i) for i in range(30)]
    cand = [row(i) for i in range(10)]
    regressed, report = compare(*runs(base, cand), alpha=0.05)
    assert not regressed
    assert "10 questions" in report
