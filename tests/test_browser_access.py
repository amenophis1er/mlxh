"""Browser clients on this machine can read the server's answers; websites cannot."""

import sys
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from mlxh import browser_access, cli, serve_app
from mlxh import manager_app as manager
from mlxh.browser_access import allowed, checked

EXTENSION = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
WEBSITE = "https://example.com"
ALLOW = "access-control-allow-origin"


@pytest.mark.parametrize("origin", [
    EXTENSION, "moz-extension://2c127fa4-62c7-4e3f-9c1e-000000000000",
    "safari-web-extension://ABCD-12", "http://localhost:3000", "http://127.0.0.1:5173",
    "https://localhost", "http://[::1]:8080",
])
def test_extensions_and_pages_on_this_machine_are_local(origin):
    assert allowed(origin, "local")
    assert not allowed(origin, "off") and not allowed(origin, "")


@pytest.mark.parametrize("origin", [
    WEBSITE, "http://localhost.example.com", "http://127.0.0.1.example.com",
    "https://example.com:1060", "null", "file://", "ftp://localhost", "http://[::1", "",
])
def test_anything_else_is_not_local(origin):
    assert not allowed(origin, "local")


def test_a_star_names_every_origin():
    assert allowed(WEBSITE, "*") and allowed("null", "*") and allowed(EXTENSION, "local, *")


def test_an_origin_can_be_named_exactly():
    setting = "https://Example.com/, http://10.0.0.5:3000"
    assert allowed(WEBSITE, setting) and allowed("http://10.0.0.5:3000", setting)
    assert not allowed("https://example.com:8443", setting)
    assert not allowed("https://other.example.com", setting)
    assert not allowed(EXTENSION, setting)
    assert allowed(EXTENSION, setting + ",local")
    assert allowed("HTTPS://EXAMPLE.COM", setting)


def test_a_setting_is_stored_tidied():
    assert checked(" Local , https://Example.com/ ") == "local,https://example.com"
    assert checked("*") == "*" and checked("off") == "off" and checked("") == "off"
    assert checked(EXTENSION) == EXTENSION


@pytest.mark.parametrize("setting", [
    "example.com", "localhost:3000", "https://example.com/app", "https://example.com?x=1",
    "https://example.com#top", "local,nonsense", "https://", "http://[::1",
])
def test_an_entry_that_is_not_an_origin_is_refused(setting):
    with pytest.raises(ValueError):
        checked(setting)


def test_config_takes_origins_and_refuses_what_is_not_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "HOME", tmp_path)
    monkeypatch.setattr(cli, "CONFIG", tmp_path / "config.json")
    assert cli.load_config()["cors_origins"] == browser_access.DEFAULT == "local"
    cli.cmd_config(NS(key="cors_origins", value="local, https://Example.com"))
    assert cli.load_config()["cors_origins"] == "local,https://example.com"
    with pytest.raises(SystemExit):
        cli.cmd_config(NS(key="cors_origins", value="example.com"))
    assert "origins like https://example.com" in capsys.readouterr().err
    assert cli.load_config()["cors_origins"] == "local,https://example.com"


def test_a_pinned_server_is_told_the_setting(tmp_path):
    cfg = {**cli.DEFAULTS, "cors_origins": "off"}
    argv = cli.serve_argv(cfg, "m", str(tmp_path))
    assert argv[argv.index("--cors-origins") + 1] == "off"


@pytest.fixture
def served(monkeypatch):
    """The manager with no models, and what it is set to."""
    cfg = {"worker_idle_timeout_s": 300, "models_dir": "/models"}
    monkeypatch.setattr(manager, "CFG", cfg)
    monkeypatch.setattr(manager, "MODELS", {})
    monkeypatch.setattr("mlxh.cli.discover", lambda _cfg: {})
    monkeypatch.setattr(manager, "ModelWorkers", lambda *a, **k: NS(close=lambda: None))
    with TestClient(manager.app) as client:
        yield client, cfg


def test_an_extension_reads_the_model_list(served):
    client, _cfg = served
    answer = client.get("/v1/models", headers={"Origin": EXTENSION})
    assert answer.status_code == 200 and answer.json()["object"] == "list"
    assert answer.headers[ALLOW] == EXTENSION and answer.headers["vary"] == "Origin"


def test_a_website_gets_the_answer_but_may_not_read_it(served):
    client, _cfg = served
    answer = client.get("/v1/models", headers={"Origin": WEBSITE})
    assert answer.status_code == 200 and ALLOW not in answer.headers


def test_a_client_that_is_not_a_browser_sees_no_difference(served):
    client, _cfg = served
    answer = client.get("/v1/models")
    assert answer.status_code == 200
    assert ALLOW not in answer.headers and "vary" not in answer.headers


def test_an_error_can_be_read_too(served):
    client, _cfg = served
    answer = client.post("/v1/chat/completions", json={"model": "missing"},
                         headers={"Origin": EXTENSION})
    assert answer.status_code == 404 and answer.headers[ALLOW] == EXTENSION


def preflight(client, origin, **extra):
    return client.options("/v1/chat/completions", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST", **extra})


def test_a_browser_asking_first_is_told_it_may_send(served):
    client, _cfg = served
    answer = preflight(client, EXTENSION,
                       **{"Access-Control-Request-Headers": "authorization,content-type"})
    assert answer.status_code == 204 and answer.content == b""
    assert answer.headers[ALLOW] == EXTENSION and answer.headers["vary"] == "Origin"
    assert "POST" in answer.headers["access-control-allow-methods"]
    assert answer.headers["access-control-allow-headers"] == "authorization,content-type"
    assert answer.headers["access-control-max-age"] == "600"
    assert "access-control-allow-private-network" not in answer.headers


def test_a_browser_asking_about_a_local_address_is_told_so(served):
    client, _cfg = served
    answer = preflight(client, EXTENSION, **{"Access-Control-Request-Private-Network": "true"})
    assert answer.headers["access-control-allow-private-network"] == "true"
    assert "access-control-allow-headers" not in answer.headers


def test_a_website_asking_first_is_refused(served):
    client, _cfg = served
    answer = preflight(client, WEBSITE)
    assert answer.status_code == 403 and ALLOW not in answer.headers
    assert "mlxh config cors_origins" in answer.json()["detail"]


def test_an_options_request_that_asks_nothing_is_left_to_the_server(served):
    client, _cfg = served
    answer = client.options("/v1/nothing", headers={"Origin": EXTENSION})
    assert answer.status_code == 404 and answer.headers[ALLOW] == EXTENSION


def test_the_setting_is_read_at_each_request(served):
    client, cfg = served
    cfg["cors_origins"] = "off"
    assert ALLOW not in client.get("/v1/models", headers={"Origin": EXTENSION}).headers
    assert preflight(client, EXTENSION).status_code == 403
    cfg["cors_origins"] = WEBSITE
    assert client.get("/v1/models", headers={"Origin": WEBSITE}).headers[ALLOW] == WEBSITE
    cfg["cors_origins"] = "*"
    assert preflight(client, "https://anything.example").status_code == 204


def test_a_worker_that_named_the_origin_already_is_not_repeated():
    headers = browser_access.MutableHeaders(
        {"Access-Control-Allow-Origin": EXTENSION, "Vary": "Accept-Encoding, Origin"})
    browser_access._name(headers, EXTENSION)
    assert headers.getlist(ALLOW) == [EXTENSION]
    assert headers["vary"] == "Accept-Encoding, Origin"
    other = browser_access.MutableHeaders({"Vary": "Accept-Encoding"})
    browser_access._name(other, EXTENSION)
    assert other["vary"] == "Accept-Encoding, Origin"


def test_a_pinned_server_answers_browsers_the_same_way(monkeypatch):
    client = TestClient(serve_app.app)
    assert client.get("/v1/models", headers={"Origin": EXTENSION}).headers[ALLOW] == EXTENSION
    assert ALLOW not in client.get("/v1/models", headers={"Origin": WEBSITE}).headers
    assert preflight(client, EXTENSION).status_code == 204
    monkeypatch.setitem(serve_app.SETTINGS, "cors_origins", "off")
    assert ALLOW not in client.get("/v1/models", headers={"Origin": EXTENSION}).headers


def test_a_pinned_server_takes_the_setting_it_is_started_with(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(serve_app, "SETTINGS", dict(serve_app.SETTINGS))
    monkeypatch.setattr(serve_app, "MODEL_ID", "model")
    monkeypatch.setattr(serve_app, "engine", None)
    monkeypatch.setattr("mlxh.image_models.model_kind", lambda _path: "text")
    monkeypatch.setattr(serve_app, "InferenceEngine",
                        lambda *a, **k: NS(start=lambda: started.append(a)))
    monkeypatch.setitem(sys.modules, "uvicorn", NS(run=lambda *a, **k: None))
    monkeypatch.setattr("sys.argv", ["serve", "--model-path", str(tmp_path),
                                     "--cors-origins", WEBSITE])
    serve_app.main()
    assert started and serve_app.SETTINGS["cors_origins"] == WEBSITE
    client = TestClient(serve_app.app)
    assert client.get("/v1/models", headers={"Origin": WEBSITE}).headers[ALLOW] == WEBSITE
    assert ALLOW not in client.get("/v1/models", headers={"Origin": EXTENSION}).headers
