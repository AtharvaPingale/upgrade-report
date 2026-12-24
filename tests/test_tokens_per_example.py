"""Per-example token usage in the report."""

import copy
import json

import pytest
from conftest import FIXTURES, base_config, write_config

from upgrade_report.config import Price, load_config
from upgrade_report.cost import tokens_per_example
from upgrade_report.dataset import Example
from upgrade_report.pipeline import RunOptions, run
from upgrade_report.records import ArmRun, RunRecord
from upgrade_report.render import render_client_html, render_markdown


def _arm(name, repeats):
    """repeats: one {example_id: (input, output) | None} per repeat."""
    return [ArmRun(name, i, f"{name}{i}", {}, records={
        eid: RunRecord(eid, {"answer": "x"},
                       usage={name: {"input_tokens": u[0], "output_tokens": u[1]}} if u else None)
        for eid, u in rep.items()}) for i, rep in enumerate(repeats)]


def test_averages_repeats_and_sorts_by_change():
    examples = [Example(i, {"question": i}) for i in ("small", "big", "one_arm", "none")]
    base = _arm("a", [{"small": (100, 10), "big": (100, 10), "one_arm": (5, 5), "none": None},
                      {"small": (100, 20), "big": (100, 10), "one_arm": (5, 5), "none": None}])
    cand = _arm("b", [{"small": (100, 20), "big": (50, 10), "one_arm": None, "none": None}])
    rows = tokens_per_example(examples, base, cand, {"a": Price(input_per_mtok=1, output_per_mtok=2)})
    assert [r["example_id"] for r in rows] == ["big", "small", "one_arm"]
    assert [r["total_delta"] for r in rows] == [-50, 5, None]
    small = rows[1]
    assert small["baseline"] == {"input": 100, "output": 15, "usd": pytest.approx(130 / 1e6), "calls": 2}
    assert small["candidate"]["usd"] is None  # no price for that model
    assert rows[2]["candidate"] is None


def test_report_has_every_example_and_markdown_shows_the_largest(tmp_path, no_network):
    cfg = base_config(tmp_path, report={"formats": ["json", "md"], "max_examples": 4})
    result = run(load_config(write_config(tmp_path, cfg)), RunOptions(log=lambda m: None))
    comparison = result.report["comparisons"][0]
    rows = comparison["tokens_per_example"]
    assert len(rows) == 60
    mean = sum(r["candidate"]["input"] for r in rows) / 60
    assert abs(mean - comparison["cost"]["candidate"]["input_tokens_per_query"]) < 1e-6
    assert "Tokens per example (60, showing the 4 largest changes)" in result.paths["md"].read_text()


def test_older_reports_still_render_and_clients_do_not_see_the_table():
    report = json.loads((FIXTURES / "report_sample.json").read_text())
    assert "Tokens per example" in render_markdown(report)
    assert "Tokens per example" not in render_client_html(report)
    old = copy.deepcopy(report)
    old.pop("max_examples")
    for c in old["comparisons"]:
        c.pop("tokens_per_example")
    assert "Tokens per example" not in render_markdown(old)
