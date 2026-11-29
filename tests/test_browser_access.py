"""Browser clients on this machine can read the server's answers; websites cannot."""

import sys
from types import SimpleNamespace as NS

import anyio
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from mlxh import browser_access, cli, serve_app
from mlxh import manager_app as manager
from mlxh.browser_access import allowed, checked

EXTENSION = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
WEBSITE = "https://example.com"
ALLOW = "access-control-allow-origin"


@pytest.mark.parametrize("origin", [
    EXTENSION, "moz-extension://2c127fa4-62c7-4e3f-9c1e-000000000000",
    "safari-web-extension://ABCD-12", "http://localhost:3000", "http://127.0.0.1:5173",
    "https://localhost", "http://[::1]:8080", "http://app.localhost:3000",
])
def test_extensions_and_pages_on_this_machine_are_local(origin):
    assert allowed(origin, "local")
    assert not allowed(origin, "off") and not allowed(origin, "")


@pytest.mark.parametrize("origin", [
    WEBSITE, "http://localhost.example.com", "http://127.0.0.1.example.com",
    "https://example.com:1060", "null", "file://", "ftp://localhost", "http://[::1", "",
    "http://example.com@localhost", "http://localhost@example.com", "http://localhost/page",
    "http://localhost:port", "http://localhost:", "http://localhost?x", "chrome-extension:abc",
    "chrome-extension://", "http://localhost.", "http://localhost:99999",
    "http://notlocalhost", "http://local\nhost", "http://localhost ", "evil-extension://abc",
    "x-chrome-extension://abc", "local", "*", "off",
])
def test_anything_else_is_not_local(origin):
    assert not allowed(origin, "local")


def test_a_star_names_every_origin():
    assert allowed(WEBSITE, "*") and allowed("null", "*") and allowed(EXTENSION, "local, *")


def test_off_is_nobody_whatever_else_is_given():
    assert not allowed(WEBSITE, "off, *") and not allowed(EXTENSION, "local,off")
    assert not allowed(WEBSITE, f"off,{WEBSITE}")


@pytest.mark.parametrize("word", ["local", "*", "off"])
def test_a_word_of_the_setting_is_not_an_origin(word):
    assert not allowed(word, "local,*") and not allowed(word, word)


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
    # a browser leaves out the port its scheme implies, so the stored entry does too
    assert checked("https://example.com:443, http://example.com:80") == (
        "https://example.com,http://example.com")
    assert checked("https://example.com:80,http://[::1]:8080") == (
        "https://example.com:80,http://[::1]:8080")


@pytest.mark.parametrize("setting", [
    "example.com", "localhost:3000", "https://example.com/app", "https://example.com?x=1",
    "https://example.com#top", "local,nonsense", "https://", "http://[::1",
    "https://user@example.com", "https://example.com:port", "https://example.com:99999",
    "https://example.com:", "--bad", "https://*.example.com", "https://exa mple.com",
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
    assert "--cors-origins=off" in cli.serve_argv(cfg, "m", str(tmp_path))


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


def test_the_origin_is_named_as_it_was_written(served):
    client, _cfg = served
    answer = client.get("/v1/models", headers={"Origin": "HTTP://LocalHost:3000"})
    assert answer.headers[ALLOW] == "HTTP://LocalHost:3000"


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
    assert answer.headers["access-control-allow-methods"] == (
        "GET, POST, PUT, PATCH, DELETE, OPTIONS")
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
    assert "`mlxh config cors_origins` and restart" in answer.json()["detail"]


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
    other = browser_access.MutableHeaders({"Vary": "Accept-Encoding, X-Original-Host"})
    browser_access._name(other, EXTENSION)
    assert other["vary"] == "Accept-Encoding, X-Original-Host, Origin"


def test_a_body_refused_as_too_large_can_be_read_too():
    answer = TestClient(serve_app.app).post(
        "/v1/images/generations", content=b"x" * (300 * 1024),
        headers={"Origin": EXTENSION, "Content-Type": "application/json"})
    assert answer.status_code == 413 and answer.headers[ALLOW] == EXTENSION


class Started(Exception):
    pass


def start(monkeypatch, tmp_path, *words):
    """The command `mlxh serve ...` would run."""
    def execv(_program, argv):
        raise Started(argv)
    monkeypatch.setattr(cli, "HOME", tmp_path)
    monkeypatch.setattr(cli, "CONFIG", tmp_path / "config.json")
    monkeypatch.setattr(cli.os, "execv", execv)
    monkeypatch.setattr("sys.argv", ["mlxh", "serve", *words])
    with pytest.raises(Started) as started:
        cli.main()
    return started.value.args[0]


def test_one_run_can_be_given_its_own_setting(monkeypatch, tmp_path, capsys):
    argv = start(monkeypatch, tmp_path, "--cors-origins", "Off")
    assert argv[1:3] == ["-m", "mlxh.manager_app"]
    assert argv[argv.index("--cors-origins") + 1] == "off"
    assert "--cors-origins" not in start(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.argv", ["mlxh", "serve", "--cors-origins", "example.com"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--cors-origins" in capsys.readouterr().err


def test_a_pinned_server_can_be_given_its_own_setting(tmp_path):
    argv = cli.serve_argv(dict(cli.DEFAULTS), "m", str(tmp_path), {"cors_origins": WEBSITE})
    assert argv[-1] == f"--cors-origins={WEBSITE}"


def test_the_manager_takes_the_setting_of_its_run(monkeypatch):
    ran = []
    monkeypatch.setattr(manager, "CFG", {})
    monkeypatch.setattr("mlxh.cli.load_config", lambda: dict(cli.DEFAULTS))
    monkeypatch.setitem(sys.modules, "uvicorn", NS(run=lambda *a, **k: ran.append(k)))
    monkeypatch.setattr("sys.argv", ["manager", "--cors-origins", WEBSITE])
    manager.main()
    assert ran and manager.CFG["cors_origins"] == WEBSITE
    monkeypatch.setattr("sys.argv", ["manager"])
    manager.main()
    assert manager.CFG["cors_origins"] == "local"


def test_a_pinned_server_answers_browsers_the_same_way(monkeypatch):
    client = TestClient(serve_app.app)
    assert client.get("/v1/models", headers={"Origin": EXTENSION}).headers[ALLOW] == EXTENSION
    assert ALLOW not in client.get("/v1/models", headers={"Origin": WEBSITE}).headers
    assert preflight(client, EXTENSION).status_code == 204
    monkeypatch.setitem(serve_app.SETTINGS, "cors_origins", "off")
    assert ALLOW not in client.get("/v1/models", headers={"Origin": EXTENSION}).headers


@pytest.mark.parametrize("stored,reads", [(WEBSITE, WEBSITE), ("--bad", None), ("", None)])
def test_a_pinned_server_takes_the_setting_it_is_started_with(
        monkeypatch, tmp_path, stored, reads):
    """Whatever the config file holds, edited by hand or not, the server starts."""
    started = []
    told = cli.serve_argv({**cli.DEFAULTS, "cors_origins": stored}, "m", str(tmp_path))[-1]
    monkeypatch.setattr(serve_app, "SETTINGS", dict(serve_app.SETTINGS))
    monkeypatch.setattr(serve_app, "MODEL_ID", "model")
    monkeypatch.setattr(serve_app, "engine", None)
    monkeypatch.setattr("mlxh.image_models.model_kind", lambda _path: "text")
    monkeypatch.setattr(serve_app, "InferenceEngine",
                        lambda *a, **k: NS(start=lambda: started.append(a)))
    monkeypatch.setitem(sys.modules, "uvicorn", NS(run=lambda *a, **k: None))
    monkeypatch.setattr("sys.argv", ["serve", "--model-path", str(tmp_path), told])
    serve_app.main()
    assert started and serve_app.SETTINGS["cors_origins"] == stored
    client = TestClient(serve_app.app)
    assert client.get("/v1/models", headers={"Origin": WEBSITE}).headers.get(ALLOW) == reads
    assert ALLOW not in client.get("/v1/models", headers={"Origin": EXTENSION}).headers


def wrapped(route):
    app = Starlette(routes=[Route("/", route)])
    app.add_middleware(browser_access.BrowserAccess, setting=lambda: "local")
    return app


def test_a_stream_is_named_and_arrives_whole():
    async def route(_request):
        async def parts():
            for part in ("data: one\n\n", "data: two\n\n"):
                yield part
        return StreamingResponse(parts(), media_type="text/event-stream")

    answer = TestClient(wrapped(route)).get("/", headers={"Origin": EXTENSION})
    assert answer.headers[ALLOW] == EXTENSION
    assert answer.headers["content-type"].startswith("text/event-stream")
    assert answer.text == "data: one\n\ndata: two\n\n"


def test_a_crash_still_reaches_the_server_and_the_page_can_read_that_it_happened():
    async def route(_request):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        TestClient(wrapped(route)).get("/", headers={"Origin": EXTENSION})
    with pytest.raises(RuntimeError, match="boom"):
        TestClient(wrapped(route)).get("/")
    quiet = TestClient(wrapped(route), raise_server_exceptions=False)
    answer = quiet.get("/", headers={"Origin": EXTENSION})
    assert answer.status_code == 500 and answer.headers[ALLOW] == EXTENSION
    assert answer.json() == {"detail": "Internal Server Error"}
    assert ALLOW not in quiet.get("/", headers={"Origin": WEBSITE}).headers


def test_a_crash_after_the_answer_began_is_not_answered_twice():
    async def route(_request):
        async def parts():
            yield "data: one\n\n"
            raise RuntimeError("boom")
        return StreamingResponse(parts(), media_type="text/event-stream")

    sent = []

    async def call():
        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
        scope = {"type": "http", "method": "GET", "path": "/", "query_string": b"",
                 "headers": [(b"origin", EXTENSION.encode())]}
        await browser_access.BrowserAccess(route_app(route), lambda: "local")(
            scope, receive, send)

    with pytest.raises(BaseException):
        anyio.run(call)
    assert [m["type"] for m in sent].count("http.response.start") == 1


def route_app(route):
    async def app(scope, receive, send):
        response = await route(None)
        await response(scope, receive, send)
    return app
