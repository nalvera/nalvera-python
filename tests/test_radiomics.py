"""Radiomic features: with a run, in its estimate, for finished tasks, while
waiting and in downloads. Against the fake server, which follows
backend/routes/api_v1.py (tests/test_api_v1_radiomics.py)."""
from __future__ import annotations

import csv
import io
import json

import pytest

import nalvera
from fake_server import RADIOMICS_CREDITS, RADIOMICS_IMAGE, RADIOMICS_KEYS
from nalvera import budget, cli, display, messages
from nalvera.errors import (
    BudgetChoiceRequired,
    ConfigError,
    CreditCapExceeded,
    InsufficientCredits,
    InvalidRequest,
    NetworkError,
    NoFreeTasks,
    NotFound,
    NotReady,
    PermissionDenied,
    WaitInterrupted,
)

MODEL, TASK = "totalsegmentator_ct", "total"
GRID = {"shape": (4, 4, 4)}


def _bodies(server):
    return [server.tasks[t]["body"] for t in server.order if server.tasks[t]["source"] == "api"]


def _asked(server):
    """The requests for the features of a finished task."""
    return [c for c in server.calls("POST") if c["path"].endswith("/radiomics")]


def _terminal(make_client, answers=""):
    out = io.StringIO()
    return make_client(interactive=True, input=io.StringIO(answers), output=out), out


def _state(task):
    return task.radiomics["set"], task.radiomics["state"]


# ── estimate ──────────────────────────────────────────────────────────────────
def test_an_estimate_names_the_part_of_the_features(client):
    plain = client.estimate(MODEL, TASK, **GRID)
    found = client.estimate(MODEL, TASK, radiomics="Basic", **GRID)
    assert (plain["credits"], plain["radiomics_credits"]) == (1.25, 0.0)
    assert (found["credits"], found["radiomics_credits"]) == (2.25, RADIOMICS_CREDITS["basic"])


def test_without_radiomics_the_estimate_request_is_as_before(client, server):
    client.estimate(MODEL, TASK, **GRID)
    assert server.calls("POST", "/api/v1/estimate")[-1]["json"] == {
        "model": MODEL, "task": TASK, "shape": [4, 4, 4]}


@pytest.mark.parametrize("wanted", ["light", "", "107", 5])
def test_an_unknown_set_is_refused_without_a_request(client, server, scans, wanted):
    path, done = scans("a.nii.gz"), server.add_task()
    for call in (lambda: client.estimate(MODEL, TASK, radiomics=wanted, **GRID),
                 lambda: client.run(path, model=MODEL, radiomics=wanted),
                 lambda: client.estimate_run(path, model=MODEL, radiomics=wanted),
                 lambda: client.compute_radiomics(done, radiomics=wanted)):
        with pytest.raises(ConfigError) as caught:
            call()
        assert caught.value.code == "radiomics_invalid"
        assert str(caught.value) == messages.text("error.radiomics_invalid")
    assert server.requests == []


@pytest.mark.parametrize("platform", ["off", None])
def test_where_they_are_not_offered_nothing_is_read_or_sent(client, server, scans, platform):
    # Switched off, or a platform from before radiomic features (it prices the task alone).
    server.radiomics = platform
    for call in (lambda: client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic"),
                 lambda: client.estimate_run(scans("a.nii.gz"), model=MODEL, radiomics="basic"),
                 lambda: client.compute_radiomics(server.add_task())):
        with pytest.raises(PermissionDenied) as caught:
            call()
        assert caught.value.code == "radiomics_unavailable"
    assert server.calls("POST", "/api/v1/uploads") == [] == _asked(server)
    # Asked for the smallest grid: before any scan is read.
    assert [c["json"]["shape"] for c in server.calls("POST", "/api/v1/estimate")] == [[1, 1, 1]] * 3
    assert not (scans("a.nii.gz").parent.parent / "nalvera_scans.csv").exists()


def test_a_task_without_a_mask_is_refused_before_any_scan_is_read(client, server, scans):
    with pytest.raises(InvalidRequest) as caught:
        client.run(scans("a.nii.gz"), model="merlin", text="liver", radiomics="basic")
    assert caught.value.code == "radiomics_invalid"
    assert server.calls("POST", "/api/v1/uploads") == []


# ── run ───────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("wanted", ["basic", "full"])
def test_a_run_asks_for_them_with_each_task(make_client, server, scans, out, wanted):
    result = make_client().run([scans("a.nii.gz"), scans("b.nii.gz")], model=MODEL,
                               radiomics=wanted, budget="personal")
    assert [b["radiomics"] for b in _bodies(server)] == [wanted, wanted]
    assert [_state(t) for t in result] == [(wanted, "requested")] * 2
    assert result[0].radiomics["image"] == RADIOMICS_IMAGE
    features = 2 * RADIOMICS_CREDITS[wanted]
    assert result.charged_credits == 2.5 + features and server.personal_credits == 97.5 - features
    assert messages.text("run.plan_radiomics", count=2, set=wanted, credits=f"{2.5 + features:.2f}",
                         radiomics=f"{features:.2f}") in out.getvalue()


def test_a_run_without_them_sends_what_it_always_sent(client, server, scans):
    (task,) = client.run(scans("a.nii.gz"), model=MODEL, budget="personal")
    assert "radiomics" not in _bodies(server)[0] and task.radiomics is None


def test_a_run_in_the_background_takes_them(client, server, scans):
    (task,) = client.run_in_background(scans("a.nii.gz"), MODEL, budget="personal",
                                       radiomics="full").result(timeout=30)
    assert _state(task) == ("full", "requested")


def test_two_free_tasks_pay_for_a_task_with_features(make_client, server, scans, out):
    server.free_tasks_left = 2
    (task,) = make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic")
    assert server.free_tasks_left == 0 and server.personal_credits == 100.0
    assert _bodies(server)[0]["budget"] == "free"
    shown = out.getvalue()
    assert messages.text("run.plan_free_radiomics", used=2, credits="0.00") in shown
    assert messages.text("run.charge_free_radiomics") in shown
    assert messages.text("run.charge_free_radiomics") in repr(task)


def test_a_free_period_pays_for_both(make_client, server, scans, out):
    server.free_period = True
    make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic")
    assert server.personal_credits == 100.0
    assert messages.text("run.plan_free", free=1, count=1) in out.getvalue()


def test_a_single_free_task_leaves_the_features_to_the_budget(make_client, server, scans, out):
    server.free_tasks_left = 1
    (task,) = make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic")
    assert server.free_tasks_left == 0 and server.personal_credits == 99.0
    assert task.charged["credits"] == RADIOMICS_CREDITS["basic"]
    shown = out.getvalue()
    assert messages.text("run.plan_free_radiomics", used=1, credits="1.00") in shown
    features = messages.text("run.charge_personal", credits="1.00")
    assert messages.text("run.charge_free_task", charge=features) in shown


def test_free_tasks_are_counted_two_for_a_task(make_client, server, scans, out):
    server.free_tasks_left = 3                     # a pays with two, b's own task with the third
    result = make_client().run([scans("a.nii.gz"), scans("b.nii.gz"), scans("c.nii.gz")],
                               model=MODEL, radiomics="basic")
    assert [t.charged["credits"] for t in result] == [0.0, 1.0, 2.25]
    assert messages.text("run.plan_free_radiomics", used=3, credits="3.25") in out.getvalue()
    assert result.charged_credits == 3.25


def test_the_question_names_what_is_left_to_pay(make_client, server, scans):
    server.add_lab(12, "Imaging Lab", 50.0)
    server.free_tasks_left = 1
    client, out = _terminal(make_client, "1\n")
    client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic")
    assert "1.00" in out.getvalue().split(messages.text("budget.prompt", default=2))[0]
    assert server.personal_credits == 99.0


def test_only_free_tasks_queues_what_they_pay_for_in_full(make_client, server, scans):
    server.free_tasks_left = 3
    result = make_client().run([scans("a.nii.gz"), scans("b.nii.gz")], model=MODEL,
                               radiomics="basic", budget="free")
    assert len(result) == 1 and [f.code for f in result.not_queued] == ["no_free_tasks"]
    assert result.not_queued[0].message == messages.text("run.left_out.no_free_tasks")
    assert server.free_tasks_left == 1 and server.personal_credits == 100.0


def test_only_free_tasks_and_one_left_says_why_it_is_too_few(make_client, server, scans):
    server.free_tasks_left = 1
    with pytest.raises(NoFreeTasks) as caught:
        make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="free")
    assert str(caught.value) == messages.text("error.no_free_tasks_radiomics")
    assert server.free_tasks_left == 1 and server.calls("POST", "/api/v1/uploads") == []


def test_only_free_tasks_and_none_left_says_so(make_client, server, scans):
    with pytest.raises(NoFreeTasks) as caught:
        make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="free")
    assert str(caught.value) == messages.text("error.no_free_tasks")


def test_the_cap_holds_for_the_task_and_its_features(make_client, server, scans):
    with pytest.raises(CreditCapExceeded) as caught:
        make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic", max_credits=2.0)
    assert caught.value.extra["estimate"] == 2.25
    assert server.calls("POST", "/api/v1/uploads") == []
    result = make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic",
                               budget="personal", max_credits=2.25)
    assert result.charged_credits == 2.25


def test_a_cap_never_counts_on_a_left_over_free_task(make_client, server, scans, out):
    server.free_tasks_left = 1
    with pytest.raises(CreditCapExceeded):
        make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic", max_credits=2.0)
    assert server.free_tasks_left == 1 and server.tasks == {}
    assert messages.text("run.plan_free_radiomics", used=1, credits="2.00") not in out.getvalue()


def test_under_a_cap_every_charge_counts_with_its_features(make_client, server, scans):
    result = make_client().run([scans(f"{n}.nii.gz") for n in "abc"], model=MODEL,
                               radiomics="basic", budget="personal", max_credits=6.75)
    assert result.charged_credits == 6.75 and server.personal_credits == 93.25


def test_too_few_credits_for_both_stops_before_any_upload(make_client, server, scans):
    server.personal_credits = 2.0                  # the task alone would cost 1.25
    with pytest.raises(InsufficientCredits):
        make_client().run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="personal")
    assert server.calls("POST", "/api/v1/uploads") == [] and server.personal_credits == 2.0


# ── run again ─────────────────────────────────────────────────────────────────
def test_a_repeat_without_features_says_how_to_get_them(make_client, server, scans, out):
    path = scans("a.nii.gz")
    (first,) = make_client().run(path, model=MODEL, budget="personal")
    make_client().wait(first)
    result = make_client().run(path, model=MODEL, radiomics="full", budget="personal")
    assert [(t.id, t.earlier) for t in result] == [(first.id, True)]
    assert messages.text("radiomics.none", name="a.nii.gz", task_id=first.id,
                         set="full") in out.getvalue()
    assert server.personal_credits == 98.75


@pytest.mark.parametrize("had, wanted, told", [
    ("basic", "basic", False), ("full", "basic", False), ("full", "full", False),
    ("basic", "full", True)])
def test_a_repeat_with_the_features_asked_for_says_nothing(make_client, server, scans, out, had,
                                                           wanted, told):
    path = scans("a.nii.gz")
    make_client().wait(make_client().run(path, model=MODEL, radiomics=had, budget="personal"))
    (again,) = make_client().run(path, model=MODEL, radiomics=wanted, budget="personal")
    line = messages.text("radiomics.none", name="a.nii.gz", task_id=again.id, set=wanted)
    assert again.earlier and (line in out.getvalue()) is told
    assert len(server.tasks) == 1


def test_a_repeat_whose_mask_was_edited_says_so(make_client, server, scans, out):
    path = scans("a.nii.gz")
    (task,) = make_client().run(path, model=MODEL, radiomics="basic", budget="personal")
    make_client().wait(task)
    server.tasks[task.id]["radiomics"]["outdated"] = True
    make_client().run(path, model=MODEL, radiomics="basic", budget="personal")
    assert messages.text("radiomics.outdated", name="a.nii.gz", task_id=task.id,
                         set="basic") in out.getvalue()


def test_the_features_are_no_part_of_a_scans_identity(make_client, server, scans):
    # A run that lost its answer and is started again with --radiomics finds its own task.
    path = scans("a.nii.gz")
    for number in range(2):
        with server.lock:
            server.idempotency.clear()
        make_client().run(path, model=MODEL, budget="personal", force=False,
                          radiomics="basic" if number else None)
    assert len(server.tasks) == 1


def test_a_lost_answer_charges_the_task_and_its_features_once(client, server, scans):
    server.inject("POST", "/api/v1/tasks", drop=True, after=True)
    result = client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="personal")
    assert len(server.tasks) == 1 and result.charged_credits == 2.25
    assert server.personal_credits == 97.75 and _state(result[0]) == ("basic", "requested")


# ── estimate_run ──────────────────────────────────────────────────────────────
def test_estimate_run_prices_both(client, server, scans):
    server.free_tasks_left = 5
    found = client.estimate_run([scans(f"{n}.nii.gz") for n in "abc"], model=MODEL,
                                radiomics="full")
    assert (found.credits, found.radiomics, found.radiomics_credits) == (9.75, "full", 6.0)
    assert (found.free_count, found.paid_credits) == (2, 2.0)
    shown = repr(found)
    assert messages.text("run.plan_radiomics", count=3, set="full", credits="9.75",
                         radiomics="6.00") in shown
    assert messages.text("run.plan_free_radiomics", used=5, credits="2.00") in shown
    assert server.calls("POST", "/api/v1/uploads") == [] and server.tasks == {}


def test_estimate_run_of_nothing_new_has_no_total(make_client, server, scans):
    path = scans("a.nii.gz")
    make_client().run(path, model=MODEL, radiomics="basic", budget="personal")
    found = make_client().estimate_run(path, model=MODEL, radiomics="basic")
    assert found.scans == [] and found._cost_lines() == []


def test_estimate_run_without_them_reads_as_before(client, scans):
    found = client.estimate_run([scans("a.nii.gz"), scans("b.nii.gz")], model=MODEL)
    assert (found.radiomics, found.radiomics_credits) == (None, 0.0)
    assert messages.text("estimate.total", count=2, credits="2.50") in repr(found)


@pytest.mark.parametrize("left, period, count, expected", [
    (0, False, 2, (0, [3.25, 3.25])), (1, False, 2, (0, [2.0, 3.25])),
    (2, False, 2, (1, [3.25])), (3, False, 2, (1, [2.0])), (4, False, 2, (2, [])),
    (9, False, 2, (2, [])), (0, True, 2, (2, [])), (1, False, 0, (0, []))])
def test_what_free_tasks_leave_to_pay(left, period, count, expected):
    free = {"free_tasks_left": left, "period_active": period}
    assert budget.paid_costs(free, [3.25] * count, each=2, radiomics=2.0) == expected


# ── wait ──────────────────────────────────────────────────────────────────────
def test_wait_follows_the_features_too(make_client, server, scans, out):
    client = make_client()
    (task,) = client.wait(client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic",
                                     budget="personal"))
    assert (task.state, *_state(task)) == ("completed", "basic", "done")
    shown = out.getvalue()
    for state in ("requested", "computing", "done"):
        assert messages.text("wait.radiomics", state=messages.text(f"wait.state.{state}")) in shown
    assert shown.count(messages.text("wait.radiomics", state="computing")) == 1


def test_wait_and_the_table_show_the_place_of_features_in_the_queue(client, server, out):
    ref = server.add_task(radiomics=server.features("full", *["requested"] * 4, "computing",
                                                    "done"))
    task = client.task(ref)
    place = task.radiomics["queue_position"]
    assert place > 2 and task.queue_position is None              # the task itself is finished
    assert display.task_row(task)[display.TASK_COLUMNS.index("queue")] == place
    client.wait(ref)
    waiting = messages.text("wait.radiomics", state=messages.text("wait.state.requested"))
    for at in range(1, place):
        assert out.getvalue().count(waiting + messages.text("wait.position", position=at)) == 1


@pytest.mark.parametrize("state, features, shown", [
    ("queued", None, 7), ("processing", {"state": "requested", "queue_position": 2}, None),
    ("completed", None, None), ("completed", {"state": "requested", "queue_position": 2}, 2),
    ("completed", {"state": "computing", "queue_position": 2}, None),
    ("completed", {"state": "requested"}, None),                  # a platform that says no place
    ("completed", {"state": "requested", "queue_position": "x"}, None),
    ("completed", {"state": "requested", "queue_position": 1e300}, 10 ** 9)])
def test_the_place_is_the_tasks_or_its_waiting_features(state, features, shown):
    task = nalvera.Task.from_api({"id": "AB12", "state": state, "queue_position": 7,
                                  "radiomics": features})
    assert display.queue_position(task) == shown


def test_wait_takes_a_finished_task_whose_features_are_to_come(client, server):
    done = server.add_task(radiomics=server.features("basic", "computing", "computing", "done"))
    (task,) = client.wait(done)
    assert _state(task) == ("basic", "done")
    before = len(server.requests)
    assert client.wait(task)[0] is not None and len(server.requests) == before      # final now


def test_wait_follows_many_tasks_through_the_list(client, server):
    ids = [server.add_task(radiomics=server.features("basic", "requested", "computing", "done"))
           for _ in range(6)]
    done = client.wait(ids)
    assert [t.id for t in done] == ids and {_state(t) for t in done} == {("basic", "done")}


def test_wait_says_why_features_failed_and_that_they_cost_nothing(client, server, out):
    ref = server.add_task(radiomics=server.features("basic", "computing", "failed",
                                                    error="no structure was computed"))
    (task,) = client.wait(ref)
    assert (task.state, *_state(task)) == ("completed", "basic", "failed")
    assert messages.text("wait.radiomics_failed", name=task.display_name,
                         error="no structure was computed") in out.getvalue()


def test_a_failed_task_is_told_once(client, server, scans, out):
    server.script = [("queued", 1), ("failed", None)]
    (task,) = client.wait(client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic",
                                     budget="personal"))
    assert task.state == "failed" and _state(task) == ("basic", "failed")
    assert "radiomic features failed" not in out.getvalue()


def test_features_that_do_not_move_end_the_wait_without_an_error(client, server, fake_time, out):
    ref = server.add_task(radiomics=server.features("basic", "requested"))
    (task,) = client.wait(ref)
    assert _state(task) == ("basic", "requested")
    assert 800 <= fake_time.slept <= 900
    assert messages.text("wait.radiomics_pending", count=1, ids=ref) in out.getvalue()


def test_features_that_move_are_waited_for_longer(client, server, fake_time):
    # Slower than the 15 minutes in all; each place in the queue is a change.
    refs = [server.add_task(radiomics=server.features("basic", *["requested"] * 80 * n, "done"))
            for n in range(1, 4)]
    assert {_state(t) for t in client.wait(refs)} == {("basic", "done")}
    assert fake_time.slept > 900


def test_a_timeout_during_the_features_ends_the_wait_without_an_error(client, server, fake_time,
                                                                      out):
    ref = server.add_task(radiomics=server.features("basic", "computing"))
    (task,) = client.wait(ref, timeout=60)
    assert task.state == "completed" and fake_time.slept <= 60
    assert messages.text("wait.radiomics_pending", count=1, ids=ref) in out.getvalue()


def test_a_timeout_with_a_running_task_still_raises(client, server):
    done = server.add_task(radiomics=server.features("basic", "computing"))
    going = server.add_task("processing")
    with pytest.raises(nalvera.NalveraError) as caught:
        client.wait([done, going], timeout=60)
    assert caught.value.code == "wait_timeout"


def test_a_wait_stopped_during_the_features_says_how_to_get_them(client, server, monkeypatch, out):
    ref = server.add_task(radiomics=server.features("basic", "computing"))

    def stop(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(client._transport, "pause", stop)
    with pytest.raises(WaitInterrupted):
        client.wait(ref)
    assert messages.text("wait.radiomics_pending", count=1, ids=ref) in out.getvalue()


# ── download ──────────────────────────────────────────────────────────────────
def _finished(client, server, scans, name="Doe_John.nii.gz", wanted="basic"):
    (task,) = client.wait(client.run(scans(name), model=MODEL, radiomics=wanted,
                                     budget="personal"))
    return task


def test_download_saves_the_table_under_the_scans_name(client, server, scans, env):
    task = _finished(client, server, scans)
    (path,) = client.download(task, out="results", part="radiomics")
    assert path.name == f"Doe_John__{MODEL}__{TASK}__radiomics.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [(r["structure"], r["status"]) for r in rows] == [
        ("liver", "ok"), ("spleen", "ok"), ("adrenal_gland_left", "too small")]
    assert set(RADIOMICS_KEYS) <= set(rows[0]) and rows[0]["set"] == "basic"


def test_download_saves_them_with_their_settings_as_json(client, server, scans):
    task = _finished(client, server, scans)
    (path,) = client.download(task, part="radiomics-json")
    assert path.name == f"Doe_John__{MODEL}__{TASK}__radiomics.json"
    data = json.loads(path.read_text())
    assert data["settings_version"] == "ct.v1" and data["structures"][0]["name"] == "liver"


def test_the_whole_result_stays_the_mask_alone(client, server, scans):
    task = _finished(client, server, scans)
    (path,) = client.download(task)
    assert path.name == f"Doe_John__{MODEL}__{TASK}.nii.gz"
    assert path.read_bytes() == server.result_bytes


def test_a_saved_table_is_not_downloaded_again(client, server, scans, env):
    task = _finished(client, server, scans)
    first = client.download(task, part="radiomics")
    before = len(server.calls("GET", "/result"))
    assert client.download(task, part="radiomics") == first
    assert len(server.calls("GET", "/result")) == before
    assert client.download(task, part="radiomics-json") != first      # another file


def test_a_table_computed_again_is_downloaded_again(client, server, scans, env):
    task = _finished(client, server, scans)
    (first,) = client.download(task, part="radiomics")
    (task,) = client.wait(client.compute_radiomics(task, radiomics="full"))
    (second,) = client.download(task, part="radiomics")
    assert second != first and first.exists()                       # the earlier one is kept
    assert next(csv.DictReader(second.open()))["set"] == "full"
    assert client.download(task, part="radiomics") == [second]


def test_an_outdated_table_is_saved_with_a_word(client, server, out):
    ref = server.add_task(radiomics=server.features("full", outdated=True))
    assert len(client.download(ref, part="radiomics")) == 1
    assert messages.text("radiomics.outdated", name="website-scan.nii.gz", task_id=ref,
                         set="full") in out.getvalue()


def test_a_task_without_features_says_how_to_get_them(client, server, out):
    ref = server.add_task()
    saved = client.download(ref, part="radiomics")
    assert list(saved) == [] and saved.skipped == [(ref, "none")]
    assert messages.text("radiomics.none", name="website-scan.nii.gz", task_id=ref,
                         set="basic") in out.getvalue()
    assert server.calls("GET", "/result") == []


@pytest.mark.parametrize("state", ["requested", "computing", "failed"])
def test_features_that_are_not_there_are_skipped_with_their_state(client, server, out, state):
    ref = server.add_task(radiomics=server.features("basic", state))
    saved = client.download(ref, part="radiomics")
    assert list(saved) == [] and saved.skipped == [(ref, state)]
    assert messages.text("download.radiomics_skipped", name="website-scan.nii.gz",
                         state=messages.text(f"wait.state.{state}")) in out.getvalue()


def test_a_task_object_from_before_the_features_were_ready_is_asked_about(client, server, scans):
    (task,) = client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="personal")
    client.wait(task.id)
    assert len(client.download(task, part="radiomics")) == 1


def test_download_without_tasks_saves_the_tables_not_saved_yet(client, server, scans, out):
    tasks = [_finished(client, server, scans, f"{n}.nii.gz") for n in "ab"]
    client.run(scans("plain.nii.gz"), model=MODEL, budget="personal")
    client.download(tasks[0], part="radiomics")
    saved = client.download(part="radiomics")
    assert [p.name for p in saved] == [f"b__{MODEL}__{TASK}__radiomics.csv"] and not saved.skipped
    assert list(client.download(part="radiomics")) == []
    assert messages.text("download.nothing_new",
                         path=str(client.mapping_path)) in out.getvalue()


def test_download_without_tasks_finds_a_table_computed_again(client, server, scans):
    task = _finished(client, server, scans)
    client.download(part="radiomics")
    server.tasks[task.id]["radiomics"]["outdated"] = True
    client.wait(client.compute_radiomics(task))
    assert len(client.download(part="radiomics")) == 1


def test_download_without_tasks_names_those_still_to_come(client, server, scans, out):
    server.radiomics_script = ["computing"]
    (task,) = client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="personal")
    client.wait(task, timeout=60)
    assert list(client.download(part="radiomics")) == []
    assert out.getvalue().count(messages.text("wait.radiomics_pending", count=1,
                                              ids=task.id)) == 2


# ── features of finished tasks ────────────────────────────────────────────────
def test_the_features_of_one_finished_task(client, server, out):
    ref = server.add_task()
    task = client.compute_radiomics(ref)
    assert isinstance(task, nalvera.Task) and _state(task) == ("basic", "requested")
    assert task.charged == {"source": "personal", "lab_id": None, "credits": 1.0}
    assert server.personal_credits == 99.0
    shown = out.getvalue()
    assert messages.text("radiomics.plan", count=1, set="basic", credits="1.00") in shown
    charge = messages.text("run.charge_personal", credits="1.00")
    assert messages.text("radiomics.asked", name="website-scan.nii.gz", set="basic",
                         charge=charge) in shown
    assert _state(client.wait(task)[0]) == ("basic", "done")


def test_the_features_of_several_come_back_as_a_list(client, server):
    refs = [server.add_task() for _ in range(3)]
    tasks = client.compute_radiomics(refs, "full")
    assert [t.id for t in tasks] == refs and {_state(t) for t in tasks} == {("full", "requested")}
    assert server.personal_credits == 94.0 and len(_asked(server)) == 3
    assert repr(tasks).count(messages.text("run.charge_personal", credits="2.00")) == 3


def test_a_list_of_one_and_repeated_tasks(client, server):
    ref = server.add_task()
    assert [t.id for t in client.compute_radiomics([ref, ref])] == [ref]
    assert server.personal_credits == 99.0


def test_the_objects_given_are_brought_up_to_date(client, server, scans):
    finished = client.wait(client.run(scans("a.nii.gz"), model=MODEL, budget="personal"))
    client.compute_radiomics(finished)
    assert _state(finished[0]) == ("basic", "requested")
    client.wait(finished)
    assert len(client.download(finished, part="radiomics")) == 1


def test_a_task_that_has_not_completed_is_left_out(client, server, out):
    done, going = server.add_task(), server.add_task("processing")
    tasks = client.compute_radiomics([going, done])
    assert [t.radiomics is None for t in tasks] == [True, False]
    assert messages.text("radiomics.not_completed", name="website-scan.nii.gz",
                         state=messages.text("wait.state.processing")) in out.getvalue()


def test_no_completed_task_is_an_error(client, server):
    with pytest.raises(NotReady) as caught:
        client.compute_radiomics(server.add_task("queued"))
    assert caught.value.extra["state"] == "queued" and _asked(server) == []


def test_no_task_at_all_and_a_task_that_is_gone(client, server):
    with pytest.raises(ConfigError) as caught:
        client.compute_radiomics([])
    assert caught.value.code == "no_task_ids"
    for refs in ("abcdef012345", [server.add_task(), "abcdef012345"]):
        with pytest.raises(NotFound):
            client.compute_radiomics(refs)
    assert _asked(server) == []


@pytest.mark.parametrize("had, wanted", [(("basic", "done"), "basic"), (("full", "done"), "basic"),
                                         (("basic", "computing"), "basic"),
                                         (("basic", "requested"), "full")])
def test_features_that_are_there_or_on_their_way_cost_nothing_again(client, server, out, had,
                                                                    wanted):
    ref = server.add_task(radiomics=server.features(*had))
    task = client.compute_radiomics(ref, wanted)
    assert _state(task) == had and _asked(server) == [] and server.personal_credits == 100.0
    assert messages.text("radiomics.already", name="website-scan.nii.gz", set=had[0],
                         state=messages.text(f"wait.state.{had[1]}")) in out.getvalue()


@pytest.mark.parametrize("had, wanted", [
    ({"set_": "basic"}, "full"), ({"set_": "basic", "outdated": True}, "basic")])
def test_full_after_basic_and_an_edited_mask_are_computed(client, server, had, wanted):
    ref = server.add_task(radiomics=server.features(**had))
    assert _state(client.compute_radiomics(ref, wanted)) == (wanted, "requested")
    assert server.personal_credits == 100.0 - RADIOMICS_CREDITS[wanted]


def test_failed_features_can_be_asked_for_again(client, server):
    ref = server.add_task(radiomics=server.features("basic", "failed"))
    assert _state(client.compute_radiomics(ref)) == ("basic", "requested")


def test_a_generation_is_refused_before_anything_is_charged(client, server):
    generation = client.generate("nv_generate_ctmr", "rflow-ct",
                                 {"mode": "image-only", "output_size": [256, 256, 128]},
                                 budget="personal")
    client.wait(generation)
    paid = server.personal_credits
    with pytest.raises(InvalidRequest) as caught:
        client.compute_radiomics([server.add_task(), generation.id])
    assert caught.value.code == "radiomics_invalid"
    assert generation.display_name in str(caught.value)
    assert _asked(server) == [] and server.personal_credits == paid


def test_each_calculation_takes_one_free_task_first(client, server, out):
    server.free_tasks_left = 1
    tasks = client.compute_radiomics([server.add_task(), server.add_task()])
    assert [t.charged["credits"] for t in tasks] == [0.0, 1.0]
    assert [c["json"]["budget"] for c in _asked(server)] == ["free", "personal"]
    assert messages.text("run.plan_free", free=1, count=2) in out.getvalue()


def test_only_free_tasks_for_features(client, server, out):
    with pytest.raises(NoFreeTasks):
        client.compute_radiomics(server.add_task(), budget="free")
    server.free_tasks_left = 1
    tasks = client.compute_radiomics([server.add_task(), server.add_task()], budget="free")
    assert [t.radiomics is None for t in tasks] == [False, True]
    assert messages.text("run.free_only_partial", free=1, left=1) in out.getvalue()
    assert server.personal_credits == 100.0


def test_features_on_a_lab_budget(client, server):
    server.add_lab(12, "Imaging Lab", 50.0)
    task = client.compute_radiomics(server.add_task(), budget="lab:12")
    assert task.charged["lab_id"] == 12 and server.labs[0]["balance"] == 49.0


def test_with_a_lab_the_budget_is_asked_or_required(make_client, server):
    server.add_lab(12, "Imaging Lab", 50.0)
    with pytest.raises(BudgetChoiceRequired):
        make_client().compute_radiomics(server.add_task())
    assert _asked(server) == []
    client, out = _terminal(make_client, "1\n")
    client.compute_radiomics(server.add_task())
    assert server.personal_credits == 99.0
    assert out.getvalue().count(messages.text("budget.prompt", default=2)) == 1


def test_the_cap_stops_features_before_the_first_is_asked_for(client, server):
    with pytest.raises(CreditCapExceeded) as caught:
        client.compute_radiomics([server.add_task(), server.add_task()], max_credits=1.5)
    assert str(caught.value) == messages.text("error.max_credits_radiomics", estimate="2.00",
                                              max_credits="1.50")
    assert _asked(server) == [] and server.personal_credits == 100.0


def test_too_few_credits_for_one_calculation(client, server):
    server.personal_credits = 0.5
    with pytest.raises(InsufficientCredits):
        client.compute_radiomics(server.add_task())
    assert _asked(server) == []


def test_credits_that_run_out_name_what_was_asked_for(client, server):
    server.personal_credits = 2.5
    refs = [server.add_task() for _ in range(3)]
    with pytest.raises(InsufficientCredits) as caught:
        client.compute_radiomics(refs)
    assert [t.id for t in caught.value.tasks] == refs[:2] and server.personal_credits == 0.5


def _spend_free_tasks_after_the_prices(client, server, monkeypatch, left=1):
    real = client.budgets

    def budgets():
        answer = real()
        server.free_tasks_left = 0
        return answer

    monkeypatch.setattr(client, "budgets", budgets)
    server.free_tasks_left = left


def test_a_free_task_spent_elsewhere_falls_back_to_personal(client, server, monkeypatch, out):
    _spend_free_tasks_after_the_prices(client, server, monkeypatch)
    task = client.compute_radiomics(server.add_task())
    assert task.charged["credits"] == 1.0
    first, second = _asked(server)
    assert first["headers"]["Idempotency-Key"] == second["headers"]["Idempotency-Key"]
    assert messages.text("run.free_ran_out", budget="personal") in out.getvalue()


def test_a_free_task_spent_elsewhere_never_breaks_the_cap(client, server, monkeypatch):
    _spend_free_tasks_after_the_prices(client, server, monkeypatch)
    with pytest.raises(CreditCapExceeded):
        client.compute_radiomics(server.add_task(), max_credits=0)
    assert server.personal_credits == 100.0


def test_free_tasks_spent_elsewhere_are_paid_up_to_the_cap(client, server, monkeypatch):
    _spend_free_tasks_after_the_prices(client, server, monkeypatch, left=2)
    refs = [server.add_task(), server.add_task()]
    with pytest.raises(CreditCapExceeded) as caught:
        client.compute_radiomics(refs, max_credits=1.5)
    assert [t.id for t in caught.value.tasks] == refs[:1] and server.personal_credits == 99.0


def test_only_free_tasks_never_go_on_with_credits(client, server, monkeypatch):
    _spend_free_tasks_after_the_prices(client, server, monkeypatch)
    with pytest.raises(NoFreeTasks):
        client.compute_radiomics(server.add_task(), budget="free")
    assert len(_asked(server)) == 1 and server.personal_credits == 100.0


def test_a_free_task_spent_elsewhere_never_picks_a_lab_alone(client, server, monkeypatch):
    server.add_lab(12, "Imaging Lab", 50.0)
    _spend_free_tasks_after_the_prices(client, server, monkeypatch)
    with pytest.raises(BudgetChoiceRequired):
        client.compute_radiomics(server.add_task())
    assert server.labs[0]["balance"] == 50.0 and server.personal_credits == 100.0


def test_features_asked_for_elsewhere_meanwhile_are_not_charged(client, server, monkeypatch, out):
    ref = server.add_task()
    real = client.budgets

    def budgets():
        server.tasks[ref]["radiomics"] = server.features("basic", "requested", "computing")
        return real()

    monkeypatch.setattr(client, "budgets", budgets)
    task = client.compute_radiomics(ref)
    assert _state(task) == ("basic", "computing") and server.personal_credits == 100.0
    assert messages.text("radiomics.already", name="website-scan.nii.gz", set="basic",
                         state=messages.text("wait.state.computing")) in out.getvalue()


def test_a_lost_answer_for_features_charges_once(client, server):
    server.inject("POST", "/radiomics", drop=True, after=True)
    task = client.compute_radiomics(server.add_task())
    assert len(_asked(server)) == 2 and server.personal_credits == 99.0
    assert task.charged_now and _state(task) == ("basic", "requested")


def test_a_platform_that_stops_answering_names_what_was_asked_for(client, server):
    refs = [server.add_task(), server.add_task()]
    server.inject("POST", f"{refs[1]}/radiomics", drop=True, times=99)
    with pytest.raises(NetworkError) as caught:
        client.compute_radiomics(refs)
    assert [t.id for t in caught.value.tasks] == [refs[0]] and server.personal_credits == 99.0


def test_with_too_many_waiting_the_next_one_waits_its_turn(client, server, fake_time, out):
    server.max_radiomics = 1
    busy = server.add_task(radiomics=server.features("basic", "computing"))
    real = client._transport.pause

    def pause(seconds):
        server.tasks[busy]["radiomics"]["script"] = ["done"]
        real(seconds)

    client._transport.pause = pause
    client.compute_radiomics(server.add_task())
    assert messages.text("radiomics.cap_wait", limit=1, seconds=60) in out.getvalue()
    assert len(_asked(server)) == 2 and server.personal_credits == 99.0


def test_a_key_that_may_not_queue_is_refused_on_this_computer(client, server):
    server.scopes = ["tasks:read", "results:read"]
    with pytest.raises(PermissionDenied) as caught:
        client.compute_radiomics(server.add_task())
    assert caught.value.code == "scope_missing" and _asked(server) == []


def test_the_module_function_uses_the_process_sign_in(env, server, stub_anon, no_sleep, capsys):
    assert _state(nalvera.compute_radiomics(server.add_task())) == ("basic", "requested")


# ── tables ────────────────────────────────────────────────────────────────────
def test_tables_show_the_features_only_where_a_task_has_them(client, server):
    server.add_task()
    assert messages.text("table.radiomics") not in repr(client.tasks())
    server.add_task(radiomics=server.features("full", outdated=True))
    shown = repr(client.tasks())
    assert messages.text("table.radiomics") in shown
    assert messages.text("table.radiomics_cell", set="full",
                         state=messages.text("wait.state.outdated")) in shown


def test_a_run_shows_them_beside_the_charge(client, server, scans):
    result = client.run(scans("a.nii.gz"), model=MODEL, radiomics="basic", budget="personal")
    shown = repr(result)
    assert messages.text("table.radiomics_cell", set="basic",
                         state=messages.text("wait.state.requested")) in shown
    assert messages.text("run.charge_personal", credits="2.25") in shown


# ── the command line ──────────────────────────────────────────────────────────
@pytest.fixture
def command(env, server, stub_anon, no_sleep, cli_dialect):
    """Run one ``nalvera`` command: its status, standard output and errors."""
    def run(*argv):
        out, err = io.StringIO(), io.StringIO()
        status = cli.main([str(a) for a in argv], stdin=io.StringIO(), stdout=out, stderr=err)
        return status, out.getvalue(), err.getvalue()
    return run


def _files(env):
    return sorted(p.name for p in (env / "results").glob("*"))


def test_the_run_command_saves_the_table_beside_the_result(command, server, scans, env):
    status, shown, err = command("run", scans("a.nii.gz"), "--model", MODEL, "--budget",
                                 "personal", "--radiomics", "full")
    assert status == 0, err
    assert _files(env) == [f"a__{MODEL}__{TASK}.nii.gz", f"a__{MODEL}__{TASK}__radiomics.csv"]
    assert messages.text("run.plan_radiomics", count=1, set="full", credits="3.25",
                         radiomics="2.00") in shown


def test_the_run_command_ends_with_1_when_the_features_are_not_there(command, server, scans, env):
    server.radiomics_script = ["computing", "failed"]
    status, shown, _err = command("run", scans("a.nii.gz"), "--model", MODEL, "--budget",
                                  "personal", "--radiomics", "basic")
    assert status == cli.EXIT_FAILED and _files(env) == [f"a__{MODEL}__{TASK}.nii.gz"]
    assert shown.count(messages.text("wait.radiomics_failed", name="a.nii.gz",
                                     error="The calculation stopped")) == 1
    assert "no radiomic features to download" not in shown


def test_a_repeat_of_the_run_command_never_saves_the_smaller_set(command, server, scans, env):
    command("run", scans("a.nii.gz"), "--model", MODEL, "--budget", "personal", "--radiomics",
            "basic")
    status, shown, _err = command("run", scans("a.nii.gz"), "--model", MODEL, "--budget",
                                  "personal", "--radiomics", "full", "--out", "again")
    (ref,) = server.tasks
    assert status == cli.EXIT_FAILED and len(list((env / "again").glob("*"))) == 1
    assert f"nalvera radiomics {ref} --set full" in shown


def test_the_estimate_command_prices_both(command, server, scans):
    server.free_tasks_left = 1
    status, shown, _err = command("estimate", scans("a.nii.gz"), "--model", MODEL,
                                  "--radiomics", "basic")
    assert status == 0
    assert messages.text("run.plan_radiomics", count=1, set="basic", credits="2.25",
                         radiomics="1.00") in shown
    assert messages.text("run.plan_free_radiomics", used=1, credits="1.00") in shown


def test_the_radiomics_command_waits_and_saves(command, server, env):
    ref = server.add_task()
    status, shown, err = command("radiomics", ref, "--budget", "personal")
    assert status == 0, err
    assert _files(env) == [f"website-scan__{MODEL}__{TASK}__radiomics.csv"]
    assert _state(nalvera.Client(quiet=True).task(ref)) == ("basic", "done")


def test_the_radiomics_command_without_waiting(command, server, env):
    refs = [server.add_task(), server.add_task()]
    status, shown, _err = command("radiomics", *refs, "--set", "full", "--budget", "personal",
                                  "--no-wait")
    assert status == 0 and not (env / "results").exists()
    assert messages.text("wait.radiomics_pending", count=2, ids=" ".join(refs)) in shown
    assert {c["json"]["radiomics"] for c in _asked(server)} == {"full"}


def test_the_radiomics_command_with_a_task_that_still_runs(command, server, env):
    status, _out, _err = command("radiomics", server.add_task(), server.add_task("processing"),
                                 "--budget", "personal")
    assert status == cli.EXIT_FAILED and len(_files(env)) == 1


def test_the_radiomics_command_stopped_by_too_few_credits(command, server):
    server.personal_credits = 1.5
    refs = [server.add_task(), server.add_task()]
    status, shown, _err = command("radiomics", *refs, "--budget", "personal")
    assert status == cli.EXIT_CREDITS
    assert messages.text("radiomics.stopped", count=1) in shown
    assert messages.text("run.no_wait_hint", ids=refs[0]) in shown
    assert messages.text("run.stopped_queued", count=1) not in shown


@pytest.mark.parametrize("argv", [["radiomics"], ["radiomics", "abc", "--set", "light"],
                                  ["run", "a.nii.gz", "--model", "m", "--radiomics", "light"],
                                  ["run", "a.nii.gz", "--model", "m", "--radiomics"]])
def test_wrong_usage_is_status_2(command, server, argv, capsys):
    assert command(*argv)[0] == cli.EXIT_USAGE and server.requests == []


def test_where_they_are_not_offered_the_command_ends_with_3(command, server):
    server.radiomics = "off"
    status, _out, err = command("radiomics", server.add_task())
    assert status == cli.EXIT_AUTH and messages.text("error.radiomics_unavailable") in err


def test_the_download_command_saves_a_table(command, server, env):
    ref = server.add_task(radiomics=server.features("full"))
    assert command("download", ref, "--part", "radiomics")[0] == 0
    assert command("download", ref, "--part", "radiomics-json")[0] == 0
    assert _files(env) == [f"website-scan__{MODEL}__{TASK}__radiomics.csv",
                           f"website-scan__{MODEL}__{TASK}__radiomics.json"]


def test_status_shows_the_features(command, server):
    ref = server.add_task(radiomics=server.features("basic", "requested", "computing"))
    status, shown, _err = command("status", ref)
    assert status == 0
    assert messages.text("wait.radiomics", state=messages.text("wait.state.computing")) in shown
