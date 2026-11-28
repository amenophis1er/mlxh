"""One memory budget for all the models a manager runs."""

import json
import threading
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi.testclient import TestClient

from mlxh import manager_app as manager
from mlxh import memory_budget, serve_app
from mlxh.engine import InferenceEngine
from mlxh.memory_budget import Resident, Room, budget_bytes, load_bytes, make_room, refusal
from mlxh.model_workers import ModelWorkers
from mlxh.prompt_cap import PromptCap, memory_bytes, memory_tokens

GB = 10**9


# ── the arithmetic ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("setting,ram,expected", [
    (24, 64 * GB, 24 * GB), (0.5, 64 * GB, GB // 2),
    (0, 64 * GB, int(64 * GB * 0.8)), (0, 0, None), (-1, 64 * GB, None),
])
def test_the_budget_is_the_setting_or_a_share_of_the_machine(setting, ram, expected):
    assert budget_bytes(setting, ram) == expected


def test_a_model_is_sized_from_its_files(tmp_path):
    (tmp_path / "weights.safetensors").write_bytes(b"x" * 2000)
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "more.bin").write_bytes(b"x" * 1000)
    assert load_bytes(tmp_path) == int(3000 * memory_budget.LOAD_FACTOR) + memory_budget.WORKING_ROOM


@pytest.mark.parametrize("resident,claim", [
    (Resident("m", 4 * GB, 30 * GB, busy=False), 4 * GB),   # idle: what it holds
    (Resident("m", 4 * GB, 30 * GB, busy=True), 30 * GB),   # working: all it may grow to
    (Resident("m", 9 * GB, 5 * GB, busy=True), 9 * GB),     # already past its plan
    (Resident("m", 4 * GB, None, busy=True), 4 * GB),       # states no plan
])
def test_a_resident_claims_its_plan_only_while_it_works(resident, claim):
    assert resident.claim == claim


def idle(name, held, since):
    return Resident(name, held * GB, 50 * GB, busy=False, idle_since=since)


def test_nothing_is_unloaded_when_the_model_fits():
    room = make_room(10 * GB, [idle("a", 20, 1), idle("b", 15, 2)], 50 * GB)
    assert (room.left, room.unload) == (15 * GB, [])
    assert [r.model for r in room.kept] == ["a", "b"]


def test_idle_models_are_unloaded_longest_idle_first_and_no_more_than_needed():
    others = [idle("recent", 10, 30), idle("oldest", 10, 10), idle("middle", 10, 20)]
    room = make_room(25 * GB, others, 50 * GB)
    assert room.unload == ["oldest"] and room.left == 30 * GB
    assert make_room(35 * GB, others, 50 * GB).unload == ["oldest", "middle"]
    assert make_room(50 * GB, others, 50 * GB).unload == ["oldest", "middle", "recent"]


def test_a_busy_model_is_never_unloaded_and_keeps_its_plan():
    busy = Resident("busy", 5 * GB, 40 * GB, busy=True)
    room = make_room(30 * GB, [busy, idle("idle", 8, 1)], 50 * GB)
    assert room.unload == ["idle"] and room.kept == [busy]
    assert room.left == 10 * GB  # still short of 30: the caller refuses


def test_the_refusal_names_who_holds_the_memory():
    room = Room(3 * GB, [], [Resident("inkling2-mini", 30 * GB, 51 * GB, busy=True)])
    text = refusal("bonsai25", 10 * GB, room, 54 * GB, loaded=False)
    assert "'bonsai25'" in text and "loading it needs about 10.0 GB" in text
    assert "3.0 GB of the 54.0 GB limit" in text
    assert "inkling2-mini is busy and may use 51.0 GB" in text
    assert "memory_limit_gb" in text
    assert "it may need up to 10.0 GB" in refusal("bonsai25", 10 * GB, room, 54 * GB, loaded=True)
    assert "0.0 GB of" in refusal("m", GB, Room(-5 * GB, [], room.kept), 54 * GB, False)


# ── what a worker says it plans to use ──────────────────────────────────────

def test_memory_bytes_is_memory_tokens_the_other_way_round():
    cost = {"per_token": 32768, "fixed": 4096, "copies": 2, "reserve": 12 * GB}
    tokens = memory_tokens(51 * GB, 16 * GB, cost)
    assert 51 * GB - 2 * 32768 * 2 < memory_bytes(tokens, 16 * GB, cost) <= 51 * GB
    assert memory_bytes(0, 16 * GB, {"per_token": 1}) == 16 * GB


def loaded_engine(monkeypatch, tmp_path, cost, limit_gb=51.0, setting=0):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))
    engine = InferenceEngine(str(tmp_path), "m", {
        **serve_app.SETTINGS, "max_prompt_tokens": setting, "memory_limit_gb": limit_gb})
    engine.runner = NS(prompt_cost=lambda: cost, supports_images=False)
    monkeypatch.setattr("mlxh.cli.total_ram_bytes", lambda: 64 * GB)
    engine.prompt_cap = engine._resolve_prompt_cap(NS(get_active_memory=lambda: 4 * GB))
    return engine


def test_a_model_whose_context_ends_first_plans_on_less_than_its_limit(monkeypatch, tmp_path):
    cost = {"per_token": 8192, "fixed": 0, "copies": 2, "reserve": 6 * GB}
    engine = loaded_engine(monkeypatch, tmp_path, cost)
    assert engine.prompt_cap.source == "context"
    assert engine.memory_ceiling_bytes == memory_bytes(131072, 4 * GB, cost) < 51 * GB
    assert engine.snapshot()["memory"] == {
        "limit_bytes": 51 * GB, "ceiling_bytes": engine.memory_ceiling_bytes}


def test_a_model_whose_memory_ends_first_plans_on_all_of_its_limit(monkeypatch, tmp_path):
    cost = {"per_token": 4 * 10**6, "fixed": 0, "copies": 2, "reserve": 6 * GB}
    engine = loaded_engine(monkeypatch, tmp_path, cost)
    assert engine.prompt_cap.source == "memory"
    assert engine.memory_ceiling_bytes == 51 * GB


@pytest.mark.parametrize("setting", [40960, -1])
def test_a_fixed_or_absent_prompt_limit_plans_on_all_of_the_limit(monkeypatch, tmp_path, setting):
    engine = loaded_engine(monkeypatch, tmp_path, {"per_token": 8192}, setting=setting)
    assert engine.memory_ceiling_bytes == 51 * GB


def test_before_it_loads_a_worker_plans_on_its_limit():
    engine = InferenceEngine("/unused", "m", {**serve_app.SETTINGS, "memory_limit_gb": 12})
    assert engine.snapshot()["memory"] == {"limit_bytes": 12 * GB, "ceiling_bytes": 12 * GB}


# ── the worker registry asks before every lease ─────────────────────────────

class Handle:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<{self.name}>"


def pool_with(make_room_, events=None):
    events = [] if events is None else events

    def start(name):
        events.append(("start", name))
        return Handle(name)

    return ModelWorkers(start, lambda handle: events.append(("stop", handle.name)),
                        idle_timeout_s=60, reap_interval_s=60, make_room=make_room_), events


def seen(asked):
    return [(model, getattr(handle, "name", None),
             sorted((n.model, getattr(n.handle, "name", None), n.busy) for n in neighbours))
            for model, handle, neighbours in asked]


def test_every_lease_asks_with_the_other_models_and_their_state():
    asked = []
    pool, _ = pool_with(lambda *args: asked.append(args) or [])
    try:
        with pool.lease("a"):
            with pool.lease("b"):
                pass
            with pool.lease("a"):
                pass
        assert seen(asked) == [
            ("a", None, []),
            ("b", None, [("a", "a", True)]),
            ("a", "a", [("b", "b", False)]),
        ]
    finally:
        pool.close()


def test_the_models_named_are_stopped_before_the_new_one_starts():
    pool, events = pool_with(lambda model, _h, others: [o.model for o in others])
    try:
        with pool.lease("a"):
            pass
        with pool.lease("b"):
            assert [row["model"] for row in pool.snapshot()] == ["b"]
        assert events == [("start", "a"), ("stop", "a"), ("start", "b")]
    finally:
        pool.close()


def test_idle_models_are_offered_in_the_order_they_went_idle():
    asked = []
    pool, _ = pool_with(lambda *args: asked.append(args) or [])
    try:
        for name in ("first", "second"):
            with pool.lease(name):
                pass
        with pool.lease("third"):
            pass
        by_name = {n.model: n.idle_since for n in asked[-1][2]}
        assert 0 < by_name["first"] <= by_name["second"]
    finally:
        pool.close()


def test_a_refused_model_is_not_started_and_can_be_asked_for_again():
    refuse = [True]

    def room(*_args):
        if refuse[0]:
            raise manager.NoRoom("no room")
        return []

    pool, events = pool_with(room)
    try:
        with pytest.raises(manager.NoRoom):
            with pool.lease("a"):
                pytest.fail("leased")
        assert events == [] and pool.snapshot() == [] and not pool._starting
        refuse[0] = False
        with pool.lease("a"):
            pass
        assert events == [("start", "a")]
    finally:
        pool.close()


def test_a_refused_request_for_a_loaded_model_does_not_count_as_running():
    refuse = [False]

    def room(*_args):
        if refuse[0]:
            raise manager.NoRoom("no room")
        return []

    pool, _ = pool_with(room)
    try:
        with pool.lease("a"):
            pass
        refuse[0] = True
        with pytest.raises(manager.NoRoom):
            with pool.lease("a"):
                pytest.fail("leased")
        row = pool.snapshot()[0]
        assert (row["active_requests"], row["state"]) == (0, "idle")
        assert row["idle_expires_in_s"] is not None
    finally:
        pool.close()


def test_a_model_in_use_is_not_stopped_and_the_question_is_asked_again():
    asked = []

    def room(model, _handle, others):
        asked.append(sorted((o.model, o.busy) for o in others))
        return [o.model for o in others if not o.busy] if model == "c" else []

    pool, events = pool_with(room)
    try:
        with pool.lease("a"):
            pass
        with pool.lease("b"):
            pass
        with pool._model_lock("a"):  # a request for a is being admitted right now
            with pool.lease("c"):
                pass
        assert asked[-2:] == [[("a", False), ("b", False)], [("a", True)]]
        assert ("stop", "b") in events and ("stop", "a") not in events
        assert sorted(row["model"] for row in pool.snapshot()) == ["a", "c"]
    finally:
        pool.close()


def test_a_model_that_took_a_request_meanwhile_is_not_stopped():
    pool, events = pool_with(lambda model, _h, others: [o.model for o in others])
    try:
        with pool.lease("a"):
            assert pool._evict("a") is False
        assert pool._evict("a") is True and pool._evict("a") is True
        assert events == [("start", "a"), ("stop", "a")]
    finally:
        pool.close()


def test_a_model_still_loading_is_counted_as_in_use():
    asked, loading, release = [], threading.Event(), threading.Event()

    def start(name):
        if name == "slow":
            loading.set()
            assert release.wait(5)
        return Handle(name)

    pool = ModelWorkers(start, lambda _h: None, idle_timeout_s=60, reap_interval_s=60,
                        make_room=lambda *args: asked.append(args) or [])

    def lease_slow():
        with pool.lease("slow"):
            pass

    thread = threading.Thread(target=lease_slow)
    thread.start()
    try:
        assert loading.wait(5)
        with pool.lease("other"):
            pass
        assert seen(asked)[-1] == ("other", None, [("slow", None, True)])
    finally:
        release.set()
        thread.join(5)
        pool.close()


def test_a_model_that_failed_to_load_is_no_longer_counted():
    asked = []

    def start(name):
        if name == "broken":
            raise RuntimeError("no weights")
        return Handle(name)

    pool = ModelWorkers(start, lambda _h: None, idle_timeout_s=60, reap_interval_s=60,
                        make_room=lambda *args: asked.append(args) or [])
    try:
        with pytest.raises(RuntimeError, match="no weights"):
            with pool.lease("broken"):
                pass
        with pool.lease("fine"):
            pass
        assert seen(asked)[-1] == ("fine", None, [])
    finally:
        pool.close()


def test_a_worker_that_died_is_not_a_neighbour():
    asked = []
    pool, _ = pool_with(lambda *args: asked.append(args) or [])
    try:
        with pool.lease("dead") as handle:
            pass
        handle.process = NS(poll=lambda: 1)
        with pool.lease("b"):
            pass
        assert seen(asked)[-1] == ("b", None, [])
    finally:
        pool.close()


def test_without_a_budget_nothing_is_asked_and_models_load_side_by_side():
    pool, events = pool_with(None)
    try:
        with pool.lease("a"), pool.lease("b"):
            assert len(pool.snapshot()) == 2
        assert events == [("start", "a"), ("start", "b")]
    finally:
        pool.close()


# ── the manager decides ─────────────────────────────────────────────────────

BUDGET = 50 * GB


def worker(held, ceiling=None, peak=None):
    return NS(url="http://w", info={
        "mlx": {"active_memory_bytes": held * GB, "cache_memory_bytes": 0,
                "last_peak_memory_bytes": peak and peak * GB},
        "memory": {"limit_bytes": BUDGET, "ceiling_bytes": ceiling and ceiling * GB}})


def beside(name, handle, busy=False, since=1.0):
    return NS(model=name, handle=handle, busy=busy, idle_since=since)


@pytest.fixture
def budget(monkeypatch, tmp_path):
    for name, size in (("big", 16), ("small", 2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "weights").write_bytes(b"")
    monkeypatch.setattr(manager, "CFG", {"memory_limit_gb": 50})
    monkeypatch.setattr(manager, "MODELS", {n: str(tmp_path / n) for n in ("big", "small")})
    monkeypatch.setattr(manager, "GRANTS", {})
    monkeypatch.setattr(manager, "PLANS", {})
    monkeypatch.setattr(manager, "_held", lambda handle: handle.info["mlx"]["active_memory_bytes"])
    sizes = {str(tmp_path / "big"): 18 * GB, str(tmp_path / "small"): 3 * GB}
    monkeypatch.setattr(memory_budget, "load_bytes", lambda path: sizes[path])


def test_a_model_alone_gets_the_whole_budget(budget):
    assert manager._make_room("big", None, []) == []
    assert manager.GRANTS == {"big": BUDGET}


def test_a_model_seen_for_the_first_time_has_idle_models_unloaded_for_it(budget):
    assert manager._make_room("big", None, [beside("small", worker(3, 10))]) == ["small"]
    assert manager.GRANTS["big"] == BUDGET


def test_a_model_known_to_need_less_loads_beside_an_idle_one(budget):
    manager.PLANS["small"] = 12 * GB
    assert manager._make_room("small", None, [beside("big", worker(30, 50))]) == []
    assert manager.GRANTS["small"] == 20 * GB  # what the idle one leaves


def test_beside_a_busy_model_a_model_gets_what_its_plan_leaves(budget):
    assert manager._make_room("big", None, [beside("small", worker(3, 12), busy=True)]) == []
    assert manager.GRANTS["big"] == 38 * GB  # 50 less the 12 the busy one may use


def test_a_model_that_cannot_load_beside_a_busy_one_is_refused(budget):
    busy = beside("big", worker(30, 50), busy=True)
    with pytest.raises(manager.NoRoom, match="loading it needs about 3.0 GB.*big is busy"):
        manager._make_room("small", None, [busy, beside("idle", worker(1, 5))])
    assert "small" not in manager.GRANTS


def test_a_loaded_model_that_may_fill_the_budget_unloads_idle_ones(budget):
    big = worker(30, 50)
    assert manager._make_room("big", big, [beside("small", worker(3, 12))]) == ["small"]
    assert manager._make_room("big", big, []) == []


def test_a_loaded_model_is_refused_while_another_is_busy_with_its_share(budget):
    with pytest.raises(manager.NoRoom, match="it may need up to 50.0 GB.*small is busy"):
        manager._make_room("big", worker(30, 50), [beside("small", worker(3, 12), busy=True)])


def test_two_models_that_fit_together_run_together(budget):
    small, other = worker(3, 12), worker(4, 20)
    assert manager._make_room("small", small, [beside("other", other, busy=True)]) == []
    assert manager._make_room("other", other, [beside("small", small, busy=True)]) == []


def test_a_model_still_loading_claims_all_it_was_granted(budget):
    manager.GRANTS["big"] = 40 * GB
    with pytest.raises(manager.NoRoom, match="big is busy and may use 40.0 GB"):
        manager._make_room("small", worker(3, 12), [beside("big", None, busy=True)])


def test_a_worker_with_no_stated_plan_is_taken_at_its_last_peak(budget):
    image = worker(6, None, peak=28)
    assert manager._ceiling(image) == 28 * GB
    with pytest.raises(manager.NoRoom):
        manager._make_room("big", worker(30, 50), [beside("image", image, busy=True)])
    assert manager._make_room("small", worker(3, None), [beside("image", image, busy=True)]) == []


@pytest.mark.parametrize("cfg", [{"memory_limit_gb": -1}, {"memory_limit_gb": 50}])
def test_with_the_budget_off_or_an_unknown_model_nothing_is_decided(budget, monkeypatch, cfg):
    monkeypatch.setattr(manager, "CFG", cfg)
    name = "big" if cfg["memory_limit_gb"] < 0 else "missing"
    manager.GRANTS[name] = GB
    busy = beside("small", worker(49, 50), busy=True)
    assert manager._make_room(name, None, [busy]) == []
    assert name not in manager.GRANTS


def test_the_budget_is_a_share_of_the_machine_by_default(monkeypatch):
    monkeypatch.setattr("mlxh.cli.total_ram_bytes", lambda: 64 * GB)
    for cfg in ({}, {"memory_limit_gb": 0}, {"memory_limit_gb": None}):
        monkeypatch.setattr(manager, "CFG", cfg)
        assert manager._budget() == int(64 * GB * 0.8)
    monkeypatch.setattr(manager, "CFG", {"memory_limit_gb": 24})
    assert manager._budget() == 24 * GB


def test_a_worker_is_started_with_the_memory_it_was_granted(budget, monkeypatch):
    monkeypatch.setattr("mlxh.image_models.model_kind", lambda _path: "language")
    monkeypatch.setattr("mlxh.cli.serve_argv", lambda _cfg, _name, _path, overrides: overrides)
    assert "memory_limit_gb" not in manager._serve_argv("big", 6000)
    manager.GRANTS["big"] = 38 * GB
    assert manager._serve_argv("big", 6000) == {
        "host": "127.0.0.1", "port": 6000, "memory_limit_gb": 38.0}


def test_a_plan_is_remembered_only_when_it_is_less_than_the_limit(budget):
    manager._remember_plan("small", {"memory": {"limit_bytes": 50 * GB, "ceiling_bytes": 12 * GB}})
    assert manager.PLANS == {"small": 12 * GB}
    for info in ({"memory": {"limit_bytes": 20 * GB, "ceiling_bytes": 20 * GB}}, {}):
        manager._remember_plan("small", info)
        assert manager.PLANS == {}
        manager.PLANS["small"] = GB


class Probe:
    """Stands in for httpx.Client in the manager."""
    reply = None

    def __init__(self, **_kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def get(self, url):
        if isinstance(self.reply, Exception):
            raise self.reply
        return httpx.Response(200, json=self.reply, request=httpx.Request("GET", url))


def test_what_a_worker_holds_is_asked_of_it_and_kept(monkeypatch):
    monkeypatch.setattr(manager.httpx, "Client", Probe)
    handle = worker(4, 12)
    Probe.reply = {"mlx": {"active_memory_bytes": 9 * GB, "cache_memory_bytes": 2 * GB}}
    assert manager._held(handle) == 11 * GB and handle.info is not None
    assert handle.info["mlx"]["active_memory_bytes"] == 9 * GB
    Probe.reply = httpx.ConnectError("gone")
    assert manager._held(handle) == 11 * GB  # what it last said
    Probe.reply = {"mlx": {"active_memory_bytes": None, "cache_memory_bytes": None}}
    assert manager._held(handle) == 0


def test_a_request_with_no_room_is_a_503_that_says_why(monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(manager, "CFG", {"worker_idle_timeout_s": 300, "models_dir": "/models"})
    monkeypatch.setattr("mlxh.cli.discover", lambda _cfg: {"alpha": Path("/models/alpha")})

    class Workers:
        def lease(self, model):
            class Lease:
                def __enter__(self):
                    raise manager.NoRoom(f"not enough memory for '{model}' right now")

                def __exit__(self, *_exc):
                    return False
            return Lease()

        def close(self):
            pass

    monkeypatch.setattr(manager, "ModelWorkers", lambda *a, **k: Workers())
    with TestClient(manager.app) as client:
        response = client.post("/v1/chat/completions", json={"model": "alpha", "messages": []})
    assert response.status_code == 503
    assert response.json()["detail"] == "not enough memory for 'alpha' right now"


def test_the_manager_hands_its_budget_to_the_registry(monkeypatch):
    from pathlib import Path
    made = {}
    monkeypatch.setattr(manager, "CFG", {"worker_idle_timeout_s": 300, "models_dir": "/models"})
    monkeypatch.setattr("mlxh.cli.discover", lambda _cfg: {"alpha": Path("/models/alpha")})
    monkeypatch.setattr(manager, "ModelWorkers",
                        lambda *a, **k: made.update(k) or NS(close=lambda: None))
    with TestClient(manager.app):
        assert made["make_room"] is manager._make_room


def test_a_model_alone_is_never_refused_whatever_it_plans(budget):
    # an image model's last peak can be over the budget: nobody else needs the room
    assert manager._make_room("small", worker(3, None, peak=70), []) == []
    assert manager._make_room("small", worker(3, 70), [beside("idle", worker(2, 5))]) == ["idle"]


def test_a_started_worker_has_its_plan_remembered(budget, monkeypatch, tmp_path):
    payload = {"runtime": {"ready": True},
               "memory": {"limit_bytes": 50 * GB, "ceiling_bytes": 12 * GB}}
    monkeypatch.setenv("MLXH_HOME", str(tmp_path))
    monkeypatch.setattr(manager, "WORKERS", None)
    monkeypatch.setattr(manager, "_serve_argv", lambda *_args: ["fake-worker"])
    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda *_a, **_k: NS(poll=lambda: None, returncode=None, pid=1))
    Probe.reply = payload
    monkeypatch.setattr(manager.httpx, "Client", Probe)
    assert manager._start_worker("small").info == payload
    assert manager.PLANS == {"small": 12 * GB}


def test_naming_a_model_that_cannot_be_stopped_does_not_ask_forever():
    asked = []

    def room(model, _handle, others):
        asked.append(model)
        return ["a"] if model == "b" else []

    pool, events = pool_with(room)
    try:
        with pool.lease("a"):
            with pool.lease("b"):  # a is in use, and the answer keeps naming it
                pass
        assert asked == ["a", "b", "b"] and ("stop", "a") not in events
    finally:
        pool.close()


def test_a_loaded_model_taking_a_request_is_no_longer_about_to_expire():
    pool, _ = pool_with(lambda *_args: [])
    try:
        with pool.lease("a"):
            pass
        assert pool.snapshot()[0]["idle_expires_in_s"] is not None
        with pool.lease("a"):
            assert pool.snapshot()[0]["idle_expires_in_s"] is None
    finally:
        pool.close()
