"""Radiomic features through the local MCP server: asked for with run_scan,
priced by estimate_cost, followed by wait_for_task, saved by
download_result. Against the fake server, through the MCP SDK's client."""
from __future__ import annotations

import pytest

from nalvera import messages
from test_mcp_support import (
    Session,
    make_tools,
    needs_dicom,
    nifti,
    prepare_env,
    run_to_end,
    sdk_ready,
    task_count,
)

pytestmark = pytest.mark.skipif(not sdk_ready(), reason="needs the mcp extra")

MODEL, TASK = "totalsegmentator_ct", "total"
SHAPE = {"model": MODEL, "shape": [100, 100, 50]}
RUN = {"paths": ["ct_a.nii.gz"], "model": MODEL, "budget": "personal", "max_credits": 10,
       "radiomics": "basic"}


@pytest.fixture
def mcp_env(server, tmp_path, monkeypatch):
    return prepare_env(server, tmp_path, monkeypatch)


@pytest.fixture
def session(mcp_env):
    tools = make_tools(mcp_env)
    yield Session(tools)
    tools.close(2.0)


def _missing(task_id, wanted):
    return messages.text("mcp.no_radiomics", task_id=task_id, set=wanted)


# ── estimate_cost ─────────────────────────────────────────────────────────────
def test_an_estimate_names_the_task_the_features_and_the_free_tasks(session, server):
    server.free_tasks_left = 1
    found = session.ok("estimate_cost", {**SHAPE, "radiomics": "full"})
    assert (found["credits"], found["task_credits"], found["radiomics_credits"]) \
        == (3.25, 1.25, 2.0)
    assert (found["free"]["available"], found["free"]["tasks_needed"]) == (False, 2)
    plain = session.ok("estimate_cost", SHAPE)
    assert (plain["credits"], plain["radiomics_credits"]) == (1.25, 0.0)
    assert (plain["free"]["available"], plain["free"]["tasks_needed"]) == (True, 1)


def test_the_estimate_of_a_folder_adds_up_each_part(session, server, mcp_env):
    server.credits_by_shape[(8, 8, 6)] = 1.5
    nifti(mcp_env, "scans/a.nii.gz", seed=1)
    nifti(mcp_env, "scans/b.nii.gz", seed=2)
    nifti(mcp_env, "scans/c.nii.gz", seed=3, shape=(9, 8, 6))
    server.personal_credits = 7.0
    found = session.ok("estimate_cost", {"model": MODEL, "path": "scans", "radiomics": "basic"})
    assert (found["credits"], found["task_credits"], found["radiomics_credits"]) \
        == (7.25, 4.25, 3.0)
    assert [b["sufficient"] for b in found["budgets"]] == [False]
    server.personal_credits = 7.25
    found = session.ok("estimate_cost", {"model": MODEL, "path": "scans", "radiomics": "basic"})
    assert [b["sufficient"] for b in found["budgets"]] == [True]


def test_a_platform_from_before_the_features_still_answers(session, server):
    server.radiomics = None
    server.add_task()
    found = session.ok("estimate_cost", SHAPE)
    assert (found["task_credits"], found["radiomics_credits"]) == (None, None)
    assert found["free"]["tasks_needed"] is None
    assert session.ok("list_tasks", {})["tasks"][0]["radiomics"] is None
    assert session.err("estimate_cost", {**SHAPE, "radiomics": "basic"})["code"] \
        == "radiomics_unavailable"


def test_the_refusals_have_their_own_code(session, server):
    assert session.err("estimate_cost", {**SHAPE, "radiomics": "light"})["code"] \
        == "invalid_arguments"
    assert session.err("estimate_cost", {**SHAPE, "model": "merlin", "radiomics": "basic"})[
        "code"] == "radiomics_invalid"
    server.radiomics = "off"
    assert session.err("estimate_cost", {**SHAPE, "radiomics": "basic"})["code"] \
        == "radiomics_unavailable"


# ── run_scan ──────────────────────────────────────────────────────────────────
def test_a_run_asks_for_the_features(session, server, mcp_env):
    nifti(mcp_env, "ct_a.nii.gz", seed=1)
    run = session.ok("run_scan", RUN)
    done = run_to_end(session, run["run_id"])
    assert done["state"] == "done" and done["charged_credits"] == 2.25
    assert done["estimate"]["credits"] == 2.25
    [scan] = done["scans"]
    assert scan["charged"] == {"source": "personal", "lab_id": None, "credits": 2.25}
    task = session.ok("get_task", {"task_id": scan["task_id"]})
    assert (task["radiomics"]["set"], task["radiomics"]["state"]) == ("basic", "requested")


def test_the_cap_holds_for_a_task_and_its_features(session, server, mcp_env):
    nifti(mcp_env, "ct_a.nii.gz", seed=1)
    server.free_tasks_left = 1                     # pays for the task alone: never counted on
    run = run_to_end(session, session.ok("run_scan", {**RUN, "max_credits": 2.0})["run_id"])
    assert run["state"] == "over_max_credits" and run["estimate"]["paid_credits"] == 2.25
    assert run["estimate"]["free_tasks"] == 0 and server.free_tasks_left == 1
    assert server.calls("POST", "/api/v1/uploads") == [] and task_count(server) == 0


@needs_dicom
def test_a_folder_of_several_scans_lists_each_with_its_features(session, server, mcp_env):
    import examples_helpers as helpers
    helpers.write_dicom(mcp_env.work / "study", (3, 5), seed=40)
    server.free_tasks_left = 3
    run = run_to_end(session, session.ok("run_scan", {**RUN, "paths": ["study"]})["run_id"])
    assert run["state"] == "needs_confirmation"
    assert [s["credits"] for s in run["series_to_confirm"]] == [2.25, 2.25]
    shown = run["estimate"]
    assert (shown["credits"], shown["free_tasks"], shown["paid_credits"]) == (4.5, 1, 2.25)


def test_two_free_tasks_pay_with_a_cap_of_zero(session, server, mcp_env):
    nifti(mcp_env, "ct_a.nii.gz", seed=1)
    server.free_tasks_left = 2
    run = run_to_end(session, session.ok("run_scan", {**RUN, "max_credits": 0})["run_id"])
    assert run["state"] == "done" and run["charged_credits"] == 0
    assert run["estimate"]["free_tasks"] == 1 and server.free_tasks_left == 0


def test_a_run_says_who_paid_the_features_of_a_free_task(session, server, mcp_env):
    nifti(mcp_env, "ct_a.nii.gz", seed=1)
    server.free_tasks_left = 1
    run = run_to_end(session, session.ok("run_scan", RUN)["run_id"])
    assert run["scans"][0]["charged"] == {"source": "personal", "lab_id": None, "credits": 1.0}
    assert run["charged_credits"] == 1.0 and server.personal_credits == 99.0


@pytest.mark.parametrize("had, wanted, told", [(None, "basic", True), ("basic", "full", True),
                                               ("basic", "basic", False),
                                               ("full", "basic", False)])
def test_an_earlier_task_without_the_features_says_how_to_get_them(session, server, mcp_env, had,
                                                                   wanted, told):
    nifti(mcp_env, "ct_a.nii.gz", seed=1)
    first = {k: v for k, v in {**RUN, "radiomics": had}.items() if v is not None}
    run_to_end(session, session.ok("run_scan", first)["run_id"])
    again = run_to_end(session, session.ok("run_scan", {**RUN, "radiomics": wanted})["run_id"])
    [scan] = again["scans"]
    assert scan["state"] == "skipped" and task_count(server) == 1
    assert scan["detail"] == (_missing(scan["task_id"], wanted) if told else None)


# ── following and saving ──────────────────────────────────────────────────────
def test_waiting_follows_the_features_of_a_completed_task(session, server):
    ref = server.add_task(radiomics=server.features("basic", "requested", "requested",
                                                    "computing", "computing", "done"))
    assert session.ok("get_task", {"task_id": ref})["radiomics"]["queue_position"] == 1
    states = []
    for _ in range(4):
        found = session.ok("wait_for_task", {"task_id": ref, "since_state": "completed"})
        states.append((found["changed"], found["task"]["radiomics"]["state"]))
        if states[-1][1] == "done" and not found["changed"]:
            break
    assert states == [(True, "computing"), (True, "done"), (False, "done")]


@pytest.mark.parametrize("state", ["done", "failed"])
def test_a_wait_returns_at_once_when_nothing_is_to_come(session, server, state):
    ref = server.add_task(radiomics=server.features("basic", state, error="no structure was "
                                                                           "computed"))
    found = session.ok("wait_for_task", {"task_id": ref})
    assert found["changed"] is False and found["waited_seconds"] < 1.0
    features = found["task"]["radiomics"]
    assert features["state"] == state
    assert features["error"] == ("no structure was computed" if state == "failed" else None)


def test_the_table_is_saved_in_the_allowed_folder(session, server, mcp_env):
    ref = server.add_task(radiomics=server.features("basic"))
    for part, extension in (("radiomics", "csv"), ("radiomics-json", "json")):
        saved = session.ok("download_result", {"task_id": ref, "part": part})
        assert (saved["path"], saved["files"]) == ("results", 1)
        assert len(list((mcp_env.work / "results").glob(f"*__radiomics.{extension}"))) == 1


def test_a_table_computed_again_is_saved_again(session, server, mcp_env):
    ref = server.add_task(radiomics=server.features("basic"))
    asked = {"task_id": ref, "part": "radiomics"}
    session.ok("download_result", asked)
    session.ok("download_result", asked)
    assert len(list((mcp_env.work / "results").glob("*.csv"))) == 1
    server.tasks[ref]["radiomics"] = server.features("full")
    session.ok("download_result", asked)
    tables = sorted((mcp_env.work / "results").glob("*.csv"))
    assert len(tables) == 2 and sum(",full," in t.read_text() for t in tables) == 1


def test_features_that_are_not_ready_give_their_state(session, server):
    ref = server.add_task(radiomics=server.features("basic", "computing"))
    error = session.err("download_result", {"task_id": ref, "part": "radiomics"})
    assert (error["code"], error["state"]) == ("not_ready", "computing")


def test_a_task_without_features_says_how_to_get_them(session, server):
    ref = server.add_task()
    error = session.err("download_result", {"task_id": ref, "part": "radiomics"})
    assert error["code"] == "local_error" and error["detail"] == _missing(ref, "basic")
    assert "website-scan" not in error["detail"]              # no original name to the assistant
