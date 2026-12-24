"""`upgrade-report clean` keeps the Markdown reports and never deletes the user's work."""

import shutil
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from upgrade_report.cli import app


def invoke(*args, **kw):
    return CliRunner().invoke(app, [str(a) for a in args], **kw)


def files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git/" not in str(p))


@pytest.fixture
def project(tmp_path, no_network, monkeypatch):
    # every test scaffolds its own `upgrade_eval`, so neither the module nor the path may leak
    def forget():
        for name in [m for m in sys.modules if m.split(".")[0] == "upgrade_eval"]:
            del sys.modules[name]

    forget()
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert invoke("init", tmp_path).exit_code == 0
    result = invoke("run", "-c", tmp_path / "config.yaml", "-f", "md", "-f", "html")
    assert result.exit_code in (0, 10), result.output
    yield tmp_path
    forget()


def test_untouched_scaffold_leaves_only_the_markdown_report(project):
    (project / "notes.txt").write_text("mine")
    result = invoke("clean", "-c", project / "config.yaml", "--yes")
    assert result.exit_code == 0, result.output
    left = files(project)
    assert len(left) == 2 and left[0] == "notes.txt" and left[1].endswith("/report.md")
    assert sorted(p.name for p in project.iterdir()) == ["notes.txt", "reports"]
    again = invoke("clean", "-c", project / "config.yaml", "--yes")
    assert again.exit_code == 0 and "Nothing to remove" in again.output


def test_declining_removes_nothing(project):
    before = files(project)
    result = invoke("clean", "-c", project / "config.yaml", input="n\n")
    assert result.exit_code == 0 and "Nothing removed" in result.output
    assert files(project) == before


def test_editing_one_file_keeps_the_whole_project(project):
    target = project / "upgrade_eval" / "target.py"
    target.write_text(target.read_text() + "# my code\n")
    assert "edited" in invoke("clean", "-c", project / "config.yaml", "--yes").output
    assert target.exists() and (project / "upgrade_eval" / "evaluators.py").exists()
    assert not list(project.rglob("report.json")) and not (project / ".upgrade-report").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_tracked_files_are_kept(project):
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["git", "-C", str(project), "add", "config.yaml"], check=True)
    assert "git tracks them" in invoke("clean", "-c", project / "config.yaml", "--yes").output
    assert (project / "config.yaml").exists()


def test_keep_cache(project):
    invoke("clean", "-c", project / "config.yaml", "--yes", "--keep-cache")
    assert (project / ".upgrade-report" / "cache.sqlite").exists()


def test_markdown_is_rendered_when_only_json_exists(project):
    md = next(project.rglob("report.md"))
    text = md.read_text()
    md.unlink()
    invoke("clean", "-c", project / "config.yaml", "--yes")
    assert md.read_text() == text
