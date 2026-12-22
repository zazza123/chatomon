"""Security policy every GitHub Actions workflow in this repository follows."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
TRUSTED_OWNERS = {"actions", "github", "pypa"}
SHA_RE = re.compile(r"[0-9a-f]{40}")


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def triggers(workflow):
    # PyYAML follows YAML 1.1 and reads the bare key `on` as the boolean True.
    return workflow.get("on", workflow.get(True))


def steps(workflow):
    for job in workflow["jobs"].values():
        yield from job.get("steps", [])


def test_there_are_workflows_to_check():
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_a_workflow_grants_no_permission_by_default(path):
    assert load(path)["permissions"] == {}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_third_party_actions_are_pinned_by_commit_sha(path):
    for step in steps(load(path)):
        uses = step.get("uses")
        if uses is None or uses.startswith("./"):
            continue
        action, _, ref = uses.partition("@")
        if action.split("/")[0] not in TRUSTED_OWNERS:
            assert SHA_RE.fullmatch(ref), f"{path.name}: pin {action} by commit SHA"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_no_workflow_runs_on_pull_request_target(path):
    # It runs with write access on a stranger's pull request, and GitHub does
    # not start it on a public repository unless the owner opts in.
    assert "pull_request_target" not in triggers(load(path))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_run_steps_never_interpolate_expressions(path):
    for step in steps(load(path)):
        assert "${{" not in step.get("run", ""), f"{path.name}: pass values to run: through env:"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_job_on_a_runner_has_a_time_limit(path):
    # Without one a step that hangs holds its job until GitHub's limit of six hours.
    for name, job in load(path)["jobs"].items():
        if "uses" in job:
            # A job that calls a workflow takes the limits of that workflow's jobs.
            continue
        limit = job.get("timeout-minutes")
        assert isinstance(limit, int), f"{path.name}: give the job {name} timeout-minutes"
        assert limit <= 30, f"{path.name}: {name} may hang for {limit} minutes"


def test_dependabot_never_raises_the_declared_lower_bounds():
    # The floors in pyproject.toml were found by bisection and are checked by the
    # `lowest` CI job, which would keep passing on silently raised values.
    config = load(ROOT / ".github" / "dependabot.yml")
    uv = next(update for update in config["updates"] if update["package-ecosystem"] == "uv")
    assert uv.get("versioning-strategy") == "widen"


def test_the_e2e_job_runs_where_the_browsers_and_their_system_packages_already_are():
    # Installing Chromium and its system packages on the runner goes through apt
    # and a download, which on a slow mirror took most of the job's time limit.
    jobs = load(ROOT / ".github" / "workflows" / "ci.yml")["jobs"]
    e2e = jobs["e2e"]
    assert e2e["container"]["image"] == (
        "mcr.microsoft.com/playwright/python:v${{ needs.playwright.outputs.version }}-noble"
    )
    # The image follows the Playwright of uv.lock, which Dependabot moves.
    assert e2e["needs"] == "playwright"
    assert all("playwright install" not in step.get("run", "") for step in e2e["steps"])
    # A failure that skips the e2e job still fails the required check.
    assert "playwright" in jobs["ci-success"]["needs"]


def test_the_release_notes_are_drafted_after_the_labels_are_set():
    # release-drafter groups by label: drafting first would leave a pull request
    # merged a moment ago under Maintenance until the next push.
    jobs = load(ROOT / ".github" / "workflows" / "release-drafter.yml")["jobs"]
    [labelling] = [
        name
        for name, job in jobs.items()
        if any("scripts/changelog_label.py" in step.get("run", "") for step in job["steps"])
    ]
    [drafting] = [
        name
        for name, job in jobs.items()
        if any("release-drafter/" in step.get("uses", "") for step in job["steps"])
    ]
    assert jobs[drafting]["needs"] == labelling
    assert jobs[labelling]["permissions"] == {"contents": "read", "pull-requests": "write"}
