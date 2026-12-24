"""`upgrade-report clean`: remove generated files and keep the Markdown reports."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .render import render_markdown

_REPORT_DIR = re.compile(r"^(aa-)?\d{8}T\d{6}Z$")


@dataclass
class CleanPlan:
    remove: list[Path] = field(default_factory=list)
    to_render: list[Path] = field(default_factory=list)  # report.json files that have no report.md yet
    reports: list[Path] = field(default_factory=list)  # the report.md files that stay
    notes: list[str] = field(default_factory=list)


def _git_tracked(base: Path, files: list[Path]) -> bool:
    try:
        out = subprocess.run(["git", "-C", str(base), "ls-files", "--", *(str(f.resolve()) for f in files)],
                             capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False  # not a git repository
    return bool(out.stdout.strip())


def _scaffold(base: Path, template: Path, plan: CleanPlan) -> None:
    """The files `init` wrote, only while all of them are still untouched."""
    pairs = [(base / p.relative_to(template), p) for p in sorted(template.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts]
    present = [(f, src) for f, src in pairs if f.is_file()]
    if not present:
        return
    # One edited file means the project is in use, and it may rely on the unedited ones.
    if any(f.read_bytes() != src.read_bytes() for f, src in present):
        plan.notes.append("keeping the project files from `init`: some of them were edited")
    elif _git_tracked(base, [f for f, _ in present]):
        plan.notes.append("keeping the project files from `init`: git tracks them")
    else:
        files = [f for f, _ in present]
        plan.remove += files
        for d in sorted({f.parent for f in files if f.suffix == ".py"}):
            plan.remove += sorted((d / "__pycache__").glob("*.pyc"))


def plan_clean(base: Path, reports: Path, cache: Path, template: Path, keep_cache: bool = False) -> CleanPlan:
    plan = CleanPlan()
    for d in sorted(p for p in reports.rglob("*") if p.is_dir() and _REPORT_DIR.match(p.name)):
        data, md = d / "report.json", d / "report.md"
        if data.is_file() and not md.is_file():
            plan.to_render.append(data)
        if data.is_file() or md.is_file():
            plan.reports.append(md)
            plan.remove += [f for f in (data, d / "report_client.html") if f.is_file()]
    if not keep_cache:
        files = [f for f in (cache, *(cache.with_name(cache.name + s) for s in ("-wal", "-shm"))) if f.is_file()]
        if files and not cache.resolve().is_relative_to(base.resolve()):
            plan.notes.append(f"keeping the cache at {cache}: it is outside this project")
        else:
            plan.remove += files
    _scaffold(base, template, plan)
    return plan


def apply_clean(plan: CleanPlan, base: Path) -> None:
    for data in plan.to_render:  # before anything is deleted, so a failure loses nothing
        data.with_name("report.md").write_text(render_markdown(json.loads(data.read_text())))
    base = base.resolve()
    for f in plan.remove:
        f.unlink(missing_ok=True)
    for parent in sorted({p for f in plan.remove for p in f.resolve().parents if p != base and p.is_relative_to(base)},
                         key=lambda p: -len(p.parts)):
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
