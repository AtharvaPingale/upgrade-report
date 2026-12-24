"""Regression tests for bugs that gave stale, wrong or needlessly harsh verdicts."""

import os
import shutil
import signal
import subprocess
import threading
import time

import fake_judge
import fake_target
import numpy as np
import pytest
from conftest import base_config, write_config

from upgrade_report import judges
from upgrade_report.analysis import compare_metric
from upgrade_report.behavior import compare_behavior
from upgrade_report.cache import Cache
from upgrade_report.config import BehaviorFlags, DecisionConfig, JudgeConfig, load_config
from upgrade_report.cost import compare_cost
from upgrade_report.dataset import Dataset, Example
from upgrade_report.errors import ConfigError, JudgeError
from upgrade_report.judge import Judge
from upgrade_report.pipeline import RunOptions, run
from upgrade_report.pool import run_all
from upgrade_report.records import ArmRun, RunRecord
from upgrade_report.scoring import Scorer, load_evaluator
from upgrade_report.tracing import NullSink
from upgrade_report.verdict import CAVEATS, decide
from upgrade_report.versioning import code_version

QUIET = RunOptions(log=lambda m: None)
EMPTY = {"flags": []}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


# -- cache keys ------------------------------------------------------------


@needs_git
def test_untracked_code_counts_and_matches_its_committed_version(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    pkg = tmp_path / "app"
    pkg.mkdir()
    (tmp_path / ".gitignore").write_text("*.log\n")
    (pkg / "target.py").write_text("A = 1\n")
    v1 = code_version([pkg], tmp_path)
    (pkg / "target.py").write_text("A = 2\n")
    v2 = code_version([pkg], tmp_path)
    assert v1 != v2
    (pkg / "debug.log").write_text("noise")
    assert code_version([pkg], tmp_path) == v2
    git("add", ".")
    git("commit", "-qm", "init")
    assert code_version([pkg], tmp_path) == v2 == code_version([pkg], tmp_path, ref="main")


@needs_git
def test_own_reports_do_not_invalidate_the_cache(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "target.py").write_text("A = 1\n")
    before = code_version([tmp_path], tmp_path, exclude=[tmp_path / "reports"])
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "report.md").write_text("x")
    assert code_version([tmp_path], tmp_path, exclude=[tmp_path / "reports"]) == before
    # an output directory above the code must not hide the code
    (tmp_path / "target.py").write_text("A = 2\n")
    assert code_version([tmp_path], tmp_path, exclude=[tmp_path.parent]) != before


def test_mistyped_target_path_is_an_error(tmp_path, no_network):
    cfg = load_config(write_config(tmp_path, base_config(tmp_path, target_paths=["ap/"])))
    with pytest.raises(ConfigError, match="no files at"):
        run(cfg, QUIET)


def test_editing_an_evaluator_helper_changes_its_hash(tmp_path):
    f = tmp_path / "helper_evals.py"
    f.write_text("LIMIT = 1\n\ndef ev(outputs):\n    return len(outputs) > LIMIT\n")
    before = load_evaluator("helper_evals:ev", tmp_path).source_hash
    f.write_text(f.read_text().replace("LIMIT = 1", "LIMIT = 2"))
    assert load_evaluator("helper_evals:ev", tmp_path).source_hash != before


# -- scoring ---------------------------------------------------------------


def test_only_failed_evaluators_are_retried(tmp_path):
    (tmp_path / "flaky_evals.py").write_text(
        "CALLS = {'flaky': 0, 'steady': 0}\n\n"
        "def flaky(outputs):\n    CALLS['flaky'] += 1\n"
        "    if CALLS['flaky'] == 1:\n        raise TimeoutError('overloaded')\n    return True\n\n"
        "def steady(outputs):\n    CALLS['steady'] += 1\n    return True\n")
    evaluators = [load_evaluator(f"flaky_evals:{n}", tmp_path) for n in ("flaky", "steady")]
    dataset = Dataset("d", "file", [Example("a", {})], "v")
    ar = ArmRun("baseline", 0, "k", {}, records={"a": RunRecord("a", {"answer": "x"})})
    cache = Cache(None)

    def score():
        scorer = Scorer(evaluators, Judge(JudgeConfig(model="j"), None), cache, NullSink(), concurrency=1)
        return scorer.score([ar], dataset)["k"]["a"]

    assert "flaky" in score()["_errors"]
    assert set(score()) == set(score()) == {"flaky", "steady"}
    import flaky_evals

    assert flaky_evals.CALLS == {"flaky": 2, "steady": 1}


@pytest.mark.parametrize("name, reply", [
    ("correctness", '{"reason": "unsure"}'),
    ("correctness", '{"correct": "false"}'),
    ("faithfulness", '{"reason": "unsure"}'),
    ("faithfulness", '{"supported": 3, "total": 2}'),
    ("faithfulness", '{"supported": -1, "total": 2}'),
])
def test_malformed_judge_replies_are_errors(name, reply):
    judge = Judge(JudgeConfig(model="j"), lambda **kw: reply)
    args = {"inputs": {"question": "q"}, "outputs": {"answer": "a", "contexts": ["c"]}, "judge": judge}
    if name == "correctness":
        args["reference_outputs"] = {"answer": "r"}
    with pytest.raises(JudgeError):
        judges.get(name)(**args)


# -- verdict ---------------------------------------------------------------


@pytest.mark.parametrize("repeats, n", [(3, 80), (1, 300), (3, 300)])
def test_equally_good_deterministic_candidate_is_rarely_blocked(repeats, n):
    """Same true accuracy, different answers, no run-to-run noise (so a noise floor of zero)."""
    decision = DecisionConfig(bootstrap_resamples=500)
    blocked = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        base = rng.random(n) < 0.85
        cand = np.where(rng.random(n) < 0.2, rng.random(n) < 0.85, base)
        m = compare_metric("acc", "primary", "binary", np.tile(base, (repeats, 1)).astype(float),
                           np.tile(cand, (repeats, 1)).astype(float), decision)
        blocked += m.blocking
    assert blocked / 200 <= 0.06


def test_uncertain_drop_is_an_explicit_caveat():
    base = np.ones((1, 40))
    cand = base.copy()
    cand[0, :5] = 0
    base[0, 5:8] = 0
    m = compare_metric("acc", "primary", "binary", base, cand, DecisionConfig(bootstrap_resamples=1000))
    assert m.status == "inconclusive" and not m.blocking
    v = decide([m], [], EMPTY, EMPTY, EMPTY, None, DecisionConfig())
    assert v.verdict == CAVEATS and v.reasons[0].startswith("possible regression on acc")


def test_fewer_failures_are_not_flagged_but_more_are():
    low = {"length_median": 10, "length_p90": 10, "refusal_rate": 0, "format_failure_rate": 0.0, "error_rate": 0.0,
           "citations_per_answer": None, "tool_calls_per_answer": None}
    high = {**low, "format_failure_rate": 0.1, "error_rate": 0.1}
    assert compare_behavior(high, low, BehaviorFlags())["flags"] == []
    assert {f["name"] for f in compare_behavior(low, high, BehaviorFlags())["flags"]} == {"format_failures", "errors"}


def test_unknown_candidate_cost_is_flagged_only_against_a_known_baseline():
    known = {"per_query_usd": 0.01, "monthly_usd": 1.0, "missing_pricing": [], "calls": 5}
    unknown = {"per_query_usd": None, "monthly_usd": None, "missing_pricing": ["new-model"], "calls": 5}
    flags = compare_cost(known, unknown, 100, BehaviorFlags())["flags"]
    assert [f["name"] for f in flags] == ["cost_unknown"] and "new-model" in flags[0]["message"]
    assert compare_cost(unknown, unknown, 100, BehaviorFlags())["flags"] == []


def test_cached_latency_is_called_out(tmp_path, no_network):
    def go(candidate):
        return run(load_config(write_config(tmp_path, base_config(tmp_path, candidate=candidate))), QUIET).report

    assert not any(c.startswith("Latency") for c in go("fake-good-b")["caveats"])
    assert any(c.startswith("Latency (candidate): 180 baseline and 0") for c in go("fake-verbose")["caveats"])


# -- stopping early --------------------------------------------------------


def test_ctrl_c_cancels_queued_calls():
    calls = []

    def slow(i):
        calls.append(i)
        time.sleep(0.05)

    threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        run_all(slow, range(100), 2)
    assert len(calls) < 50


def test_judge_drift_stops_scoring_early(tmp_path, no_network):
    fake_judge.STATE["answer_model"] = "another-judge"
    with pytest.raises(Exception, match="pinned"):
        run(load_config(write_config(tmp_path, base_config(tmp_path, use_judge=True))), QUIET)
    assert fake_target.STATE["calls"] == 360
    assert fake_judge.STATE["calls"] < 180
