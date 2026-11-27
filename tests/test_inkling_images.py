"""Inkling 2 image input: the engine keeps image parts where the template
places them, the runner turns them into a prompt (no MLX needed)."""
import base64
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from mlxh import loader, serve_app
from mlxh import responses_compat as oresp
from mlxh.engine import EngineError, InferenceEngine
from mlxh.loader import ImagePrompt, InklingRunner, PromptError

PNG = "data:image/png;base64," + base64.b64encode(b"not really a png").decode()
IMG = 9  # the placeholder token
SEE = [{"role": "user", "content": [
    {"type": "text", "text": "what is this?"},
    {"type": "image_url", "image_url": {"url": PNG}},
    {"type": "text", "text": "be brief"}]}]


def engine_for(runner, **settings):
    engine = InferenceEngine("/unused", "m", {**serve_app.SETTINGS, **settings})
    engine.runner = runner
    return engine


def parts_runner(**extra):
    return NS(supports_images=True, content_parts=True, **extra)


def test_a_runner_that_places_images_gets_the_parts_in_order():
    messages, images, tmp_files = engine_for(parts_runner())._extract_messages(SEE)
    try:
        assert images == tmp_files and Path(images[0]).read_bytes() == b"not really a png"
        assert messages[0]["content"] == [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": images[0]}},
            {"type": "text", "text": "be brief"}]
    finally:
        Path(images[0]).unlink()


def test_other_runners_still_get_the_text_and_the_image_list():
    messages, images, _ = engine_for(NS(supports_images=True))._extract_messages(SEE)
    try:
        assert messages[0]["content"] == "what is this?\nbe brief"
        assert len(images) == 1
    finally:
        Path(images[0]).unlink()


def test_text_only_parts_stay_one_string_for_every_runner():
    body = [{"role": "user", "content": [{"type": "text", "text": "a"},
                                         {"type": "text", "text": "b"}]}]
    for runner in (parts_runner(), NS(supports_images=True)):
        assert engine_for(runner)._extract_messages(body)[0][0]["content"] == "a\nb"


@pytest.mark.parametrize("kind", ["input_audio", "audio", "audio_url"])
def test_audio_reaches_the_template_by_type_for_it_to_turn_down(kind):
    body = [{"role": "user", "content": [
        {"type": "text", "text": "listen"},
        {"type": kind, kind: {"data": "AAAA", "format": "wav"}}]}]
    messages, _, _ = engine_for(parts_runner())._extract_messages(body)
    assert messages[0]["content"] == [{"type": "text", "text": "listen"}, {"type": kind}]
    messages, _, _ = engine_for(NS(supports_images=False))._extract_messages(body)
    assert messages[0]["content"] == "listen"


def test_other_parts_nobody_reads_are_left_out_as_before():
    body = [{"role": "assistant", "content": [
        {"type": "text", "text": "no"}, {"type": "refusal", "refusal": "no"}]}]
    assert engine_for(parts_runner())._extract_messages(body)[0][0]["content"] == "no"


def test_an_image_for_a_checkpoint_without_its_vision_encoder_is_a_400():
    assert InklingRunner(None, None).supports_images is False
    assert InklingRunner(None, None, processor=object()).supports_images is True
    with pytest.raises(EngineError, match="does not support images") as err:
        engine_for(InklingRunner(None, None))._extract_messages(SEE)
    assert err.value.status_code == 400


def staged(monkeypatch):
    """Record the temp files a request leaves behind."""
    made = []
    real = InferenceEngine._image_file

    def recording(self, part, tmp_files):
        made.append(real(self, part, tmp_files))
        return made[-1]

    monkeypatch.setattr(InferenceEngine, "_image_file", recording)
    return made


def test_a_prompt_the_runner_turns_down_is_a_400_and_leaves_no_file(monkeypatch):
    def template(messages, **_kw):
        raise PromptError("Inkling 2 does not accept audio input")

    made = staged(monkeypatch)
    engine = engine_for(parts_runner(template=template))
    with pytest.raises(EngineError, match="does not accept audio") as err:
        list(engine._run_generation(serve_app._request({"messages": SEE})))
    assert err.value.status_code == 400
    assert made and not Path(made[0]).exists()


def test_a_prompt_over_the_limit_leaves_no_file(monkeypatch):
    made = staged(monkeypatch)
    engine = engine_for(parts_runner(template=lambda messages, **_kw: [1] * 50),
                        max_prompt_tokens=10)
    with pytest.raises(EngineError, match="over this model's limit"):
        list(engine._run_generation(serve_app._request({"messages": SEE})))
    assert made and not Path(made[0]).exists()


def test_any_other_failure_building_the_prompt_leaves_no_file_either(monkeypatch):
    def template(messages, **_kw):
        raise RuntimeError("the processor fell over")

    made = staged(monkeypatch)
    with pytest.raises(RuntimeError, match="fell over"):
        list(engine_for(parts_runner(template=template))._run_generation(
            serve_app._request({"messages": SEE})))
    assert made and not Path(made[0]).exists()


@pytest.mark.parametrize("part", [
    {"type": "image_url"},
    {"type": "image_url", "image_url": None},
    {"type": "image_url", "image_url": {}},
    {"type": "image_url", "image_url": {"url": None}},
    {"type": "image_url", "image_url": {"url": 7}},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,é"}},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}},
    {"type": "image_url", "image_url": {"url": "data:image/png"}},
    {"type": "image_url", "image_url": {"url": "/no/such/file.png"}},
    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
])
def test_a_malformed_image_part_is_the_clients_mistake(part):
    for runner in (parts_runner(), NS(supports_images=True)):
        with pytest.raises(EngineError) as err:
            engine_for(runner)._extract_messages([{"role": "user", "content": [part]}])
        assert err.value.status_code == 400


def test_an_image_url_may_be_given_as_a_plain_string():
    body = [{"role": "user", "content": [{"type": "image_url", "image_url": PNG}]}]
    _, images, _ = engine_for(parts_runner())._extract_messages(body)
    try:
        assert Path(images[0]).read_bytes() == b"not really a png"
    finally:
        Path(images[0]).unlink()


def test_an_image_over_the_size_limit_is_a_413(monkeypatch):
    from mlxh import engine as engine_mod
    monkeypatch.setattr(engine_mod, "MAX_DECODED_IMAGE", 15)
    with pytest.raises(EngineError, match="25 MiB") as err:
        engine_for(parts_runner())._extract_messages(SEE)
    assert err.value.status_code == 413
    monkeypatch.setattr(engine_mod, "MAX_DECODED_IMAGE", 16)
    _, images, _ = engine_for(parts_runner())._extract_messages(SEE)
    Path(images[0]).unlink()


TWO = [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": PNG}},
    {"type": "text", "text": "and"},
    {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(b"a second one").decode()}}]}]


def test_each_image_part_names_its_own_file():
    messages, images, tmp_files = engine_for(parts_runner())._extract_messages(TWO)
    try:
        named = [part["image_url"]["url"] for part in messages[0]["content"]
                 if part["type"] == "image_url"]
        assert named == images and len(set(images)) == 2
        assert [Path(f).read_bytes() for f in named] == [b"not really a png", b"a second one"]
    finally:
        for file in tmp_files:
            Path(file).unlink()


def test_a_request_that_fails_at_its_second_image_leaves_no_first(monkeypatch):
    made = staged(monkeypatch)
    broken = [{"role": "user", "content": [
        TWO[0]["content"][0], {"type": "image_url", "image_url": {"url": "data:,@@"}}]}]
    with pytest.raises(EngineError, match="Malformed"):
        engine_for(parts_runner())._extract_messages(broken)
    assert len(made) == 1 and not Path(made[0]).exists()


def test_a_finished_generation_leaves_no_file(monkeypatch):
    made = staged(monkeypatch)
    seen = {}

    def template(messages, num_images=0, **_kw):
        seen["num_images"] = num_images
        return [1, 2, 3]

    def stream(prompt, images=None, **_kw):
        seen["existed"] = [Path(file).exists() for file in images]
        yield NS(text="hi", token=7, prompt_tokens=3, generation_tokens=1,
                 generation_tps=1.0, finish_reason="stop")

    runner = NS(supports_images=True, template=template, stream=stream)
    out = list(engine_for(runner)._run_generation(serve_app._request({"messages": TWO})))
    assert out[0].text == "hi"
    assert seen == {"num_images": 2, "existed": [True, True]}  # there while the model reads them
    assert len(made) == 2 and not any(Path(file).exists() for file in made)


def test_the_image_tokens_count_toward_the_prompt_limit():
    seen = {}

    def stream(prompt, **_kw):
        seen["prompt"] = prompt
        return iter(())

    prompt = ImagePrompt([1] + [IMG] * 40 + [2], [1] + [-5] * 40 + [2], [])
    runner = parts_runner(template=lambda messages, **_kw: prompt, stream=stream)
    list(engine_for(runner, max_prompt_tokens=42)._run_generation(
        serve_app._request({"messages": [{"role": "user", "content": "hi"}]})))
    assert seen["prompt"] is prompt
    with pytest.raises(EngineError, match="~42 tokens"):
        list(engine_for(runner, max_prompt_tokens=41)._run_generation(
            serve_app._request({"messages": [{"role": "user", "content": "hi"}]})))


def test_the_engine_hands_the_runner_its_image_ceiling(monkeypatch):
    pytest.importorskip("mlx.core", reason="the engine thread configures MLX")
    from mlxh import engine as engine_mod
    runner = InklingRunner(None, None)
    runner.enable_cache = lambda max_bytes: None
    runner.prompt_cost = lambda: None
    monkeypatch.setattr(engine_mod, "load_runner", lambda _path: runner)
    engine = InferenceEngine("/unused", "m", {**serve_app.SETTINGS, "max_image_pixels": 123456},
                             exit_on_load_failure=False)
    engine.start()
    engine.ready.wait(30)
    assert engine.failed is None and runner.max_image_pixels == 123456


def test_responses_audio_reaches_the_engine_as_a_part():
    body = oresp.to_openai_body({"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "listen"},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]})
    assert body["messages"][0]["content"] == [{"type": "text", "text": "listen"},
                                              {"type": "input_audio"}]


# --- the runner ---

class Pixels:
    """What the runner needs of a decoded image: a size and its bytes."""

    def __init__(self, fill, shape=(40, 80, 3)):
        self.fill, self.shape = fill, shape

    def tobytes(self):
        return bytes([self.fill]) * 8


class Tok:
    """Text in, one token per character; the placeholder is one token."""
    PLACEHOLDER = "<img>"

    def __init__(self, refusal=None):
        self.refusal, self.seen = refusal, {}

    def apply_chat_template(self, messages, **kw):
        self.seen = kw
        if self.refusal:
            raise self.refusal
        if kw["tokenize"]:
            return [1, 2, 3]
        return "".join(self.PLACEHOLDER if part["type"] == "image_url" else part["text"]
                       for message in messages for part in message["content"])

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [IMG if piece == "@" else ord(piece)
                for piece in text.replace(self.PLACEHOLDER, "@")]

    def convert_tokens_to_ids(self, token):
        assert token == self.PLACEHOLDER
        return IMG


class Processor:
    image_token = Tok.PLACEHOLDER

    def __call__(self, text, *, images):
        parts = text.split(self.image_token)
        if len(parts) - 1 != len(images):
            raise ValueError(f"The text has {len(parts) - 1} {self.image_token} "
                             f"for {len(images)} images.")
        # two tokens per 40 pixels of width, as a stand-in for the real grid
        runs = [self.image_token * (image.shape[1] // 40 * 2) for image in images]
        text = parts[0] + "".join(run + part for run, part in zip(runs, parts[1:]))
        return text, {"pixel_values": [f"pixels {image.fill}" for image in images]}


def message(*parts):
    return [{"role": "user", "content": [
        {"type": "text", "text": part} if isinstance(part, str)
        else {"type": "image_url", "image_url": {"url": part[0]}} for part in parts]}]


@pytest.fixture
def images(monkeypatch):
    """file name -> decoded image, in place of mlx-lm's load_image."""
    files = {"red.png": Pixels(1), "blue.png": Pixels(2), "wide.png": Pixels(3, (40, 160, 3))}

    def load_image(processor, file):
        if file not in files:
            raise OSError(f"cannot identify image file {file!r}")
        return files[file]

    monkeypatch.setitem(sys.modules, "mlx_lm", NS())
    monkeypatch.setitem(sys.modules, "mlx_lm.processors", NS(load_image=load_image))
    monkeypatch.setattr(loader, "_upright_fitted", lambda file, ceiling, block: file)
    return files


def runner(tok=None):
    return InklingRunner(None, tok or Tok(), Processor())


def test_a_prompt_without_images_is_tokenized_as_before():
    tok = Tok()
    prompt = InklingRunner(None, tok).template([{"role": "user", "content": "hi"}])
    assert prompt == [1, 2, 3] and type(prompt) is list
    assert tok.seen == {"tokenize": True, "add_generation_prompt": True}


def test_images_become_runs_of_placeholders_with_their_pixels(images):
    prompt = runner().template(message("ab", ("red.png",), "c", ("wide.png",), "d"),
                               effort="low")
    assert isinstance(prompt, ImagePrompt)
    assert list(prompt) == [97, 98, IMG, IMG, IMG, IMG, 99, IMG, IMG, IMG, IMG, IMG, IMG,
                            IMG, IMG, 100]
    assert prompt.images == [(2, 6, "pixels 1"), (7, 15, "pixels 3")]


def test_the_cache_key_tells_two_images_of_one_size_apart(images):
    red = runner().template(message("a", ("red.png",), "b"))
    blue = runner().template(message("a", ("blue.png",), "b"))
    again = runner().template(message("a", ("red.png",), "b"))
    assert list(red) == list(blue)
    assert red.cache_key != blue.cache_key and red.cache_key == again.cache_key
    assert red.cache_key[0] == 97 and red.cache_key[-1] == 98
    assert len(set(red.cache_key[1:5])) == 1 and red.cache_key[1] < 0


def test_the_effort_still_reaches_the_template_with_images(images):
    tok = Tok()
    runner(tok).template(message(("red.png",), "a"), thinking=False, tools=[{"x": 1}])
    assert tok.seen == {"tokenize": False, "add_generation_prompt": True,
                        "reasoning_effort": "none", "tools": [{"x": 1}]}


def test_only_inkling_asks_for_the_parts():
    assert InklingRunner.content_parts is True
    assert not hasattr(loader.TextRunner, "content_parts")
    assert not hasattr(loader.VLMRunner, "content_parts")


def test_an_image_is_fitted_to_the_ceiling_the_engine_set(images, monkeypatch):
    seen = []
    monkeypatch.setattr(loader, "_upright_fitted",
                        lambda file, ceiling, block: seen.append((file, ceiling)) or file)
    seeing = runner()
    seeing.template(message(("red.png",), "a"))
    seeing.max_image_pixels = 65536
    seeing.template(message(("red.png",), "a"))
    assert seen == [("red.png", None), ("red.png", 65536)]


def test_the_reader_opens_what_the_fit_hands_it(images, monkeypatch):
    monkeypatch.setattr(loader, "_upright_fitted", lambda file, ceiling, block: "blue.png")
    prompt = runner().template(message(("red.png",), "a"))
    assert prompt.images[0][2] == "pixels 2"


def test_an_image_in_a_tool_result_is_read_too(images):
    prompt = runner().template([
        *message("look"),
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "image_url", "image_url": {"url": "red.png"}}]}])
    assert [pixels for _, _, pixels in prompt.images] == ["pixels 1"]


def test_the_block_size_reaches_the_fit(images, monkeypatch):
    seen = []
    monkeypatch.setattr(loader, "_upright_fitted",
                        lambda file, ceiling, block: seen.append(block) or file)
    plain, blocky = runner(), runner()
    blocky.processor.block_size = 40
    plain.template(message(("red.png",), "a"))
    blocky.template(message(("red.png",), "a"))
    assert seen == [1, 40]


def test_running_out_of_memory_is_not_the_clients_image(images, monkeypatch):
    def fit(file, ceiling, block):
        raise failure

    monkeypatch.setattr(loader, "_upright_fitted", fit)
    failure = MemoryError()
    with pytest.raises(MemoryError):
        runner().template(message(("red.png",), "a"))
    failure = RuntimeError("decompression bomb")  # anything else about the image is
    with pytest.raises(PromptError, match=r"image 1 could not be read \(RuntimeError\)"):
        runner().template(message(("red.png",), "a"))


def test_a_processor_fault_is_not_dressed_up_as_a_bad_prompt(images):
    seeing = runner()
    seeing.processor = lambda text, images: 1 / 0
    seeing.processor.image_token = Tok.PLACEHOLDER
    with pytest.raises(ZeroDivisionError):
        seeing.template(message(("red.png",), "a"))


def test_each_image_in_a_prompt_gets_its_own_id_in_order(images):
    def ids(*files):
        key = runner().template(message((files[0],), "y", (files[1],), "z")).cache_key
        return [k for i, k in enumerate(key) if k < 0 and key[i - 1] != k]

    red, blue = ids("red.png", "blue.png")
    assert red != blue
    assert ids("blue.png", "red.png") == [blue, red]
    assert ids("red.png", "red.png") == [red, red]
    assert ids("red.png", "wide.png")[0] == red


def test_images_a_template_runs_together_are_a_fault_not_a_wrong_answer(images):
    with pytest.raises(RuntimeError, match="2 images, but 1 runs"):
        runner().template(message(("red.png",), ("blue.png",), "z"))


def test_a_template_refusal_with_images_is_a_prompt_error_too(images, monkeypatch):
    class TemplateError(Exception):
        pass

    monkeypatch.setitem(sys.modules, "jinja2", NS(TemplateError=TemplateError))
    tok = Tok(TemplateError("Image content is only supported for user and tool messages"))
    with pytest.raises(PromptError, match="only supported for user and tool"):
        runner(tok).template(message(("red.png",), "a"))


def test_an_image_that_cannot_be_read_names_which(images):
    with pytest.raises(PromptError) as err:
        runner().template(message(("red.png",), "a", ("gone.png",)))
    assert str(err.value) == "image 2 could not be read (OSError)"


def test_a_placeholder_typed_into_the_text_is_turned_down(images):
    with pytest.raises(PromptError, match="2 <img> for 1 images"):
        runner().template(message("see <img>", ("red.png",)))


def test_what_the_template_refuses_is_a_prompt_error(monkeypatch):
    class TemplateError(Exception):
        pass

    monkeypatch.setitem(sys.modules, "jinja2", NS(TemplateError=TemplateError))
    tok = Tok(TemplateError("Inkling 2 does not accept audio input"))
    with pytest.raises(PromptError, match="does not accept audio input"):
        InklingRunner(None, tok).template([{"role": "user", "content": [{"type": "input_audio"}]}])


def test_any_other_template_failure_is_not_dressed_up(monkeypatch):
    monkeypatch.setitem(sys.modules, "jinja2", NS(TemplateError=KeyError))
    with pytest.raises(ZeroDivisionError):
        InklingRunner(None, Tok(ZeroDivisionError())).template([{"role": "user", "content": "hi"}])


class Rows(list):
    """Embedding rows: slicing keeps the type, as an array does."""

    def __getitem__(self, item):
        rows = super().__getitem__(item)
        return Rows(rows) if isinstance(item, slice) else rows


@pytest.fixture
def embedder(monkeypatch):
    """A model whose embed_inputs gives one row per token and records the call."""
    calls = []

    def embed_inputs(tokens, *, pixel_values):
        calls.append((list(tokens), pixel_values))
        return Rows(f"row {token}" for token in tokens)

    core = NS(array=lambda values: values, eval=lambda rows: calls.append(("eval", len(rows))))
    monkeypatch.setitem(sys.modules, "mlx", NS(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    model = InklingRunner(NS(embed_inputs=embed_inputs), None, Processor())
    prompt = ImagePrompt([5, IMG, IMG, 6, IMG, IMG, 7], [5, -1, -1, 6, -2, -2, 7],
                         [(1, 3, "first"), (4, 6, "second")])
    return model, prompt, calls


@pytest.mark.parametrize("cached,tokens,pixels,rows", [
    (0, [5, IMG, IMG, 6, IMG, IMG, 7], ["first", "second"], 7),
    (1, [IMG, IMG, 6, IMG, IMG, 7], ["first", "second"], 6),
    (3, [6, IMG, IMG, 7], ["second"], 4),
    (4, [IMG, IMG, 7], ["second"], 3),
    (2, [IMG, IMG, 6, IMG, IMG, 7], ["first", "second"], 5),  # a cut inside the first image
    (5, [IMG, IMG, 7], ["second"], 2),                        # a cut inside the second
])
def test_only_images_with_tokens_left_are_encoded(embedder, cached, tokens, pixels, rows):
    model, prompt, calls = embedder
    result = model._embeddings(prompt, cached)
    # evaluated before they are handed on: the prefill runs on another stream
    assert calls == [(tokens, pixels), ("eval", rows)]
    assert len(result) == rows == len(prompt) - cached
    assert result[-1] == "row 7"


def test_no_image_left_means_plain_tokens(embedder):
    model, prompt, calls = embedder
    assert model._embeddings(prompt, 6) is None
    assert model._embeddings([1, 2, 3], 0) is None
    assert model._embeddings("text", 0) is None
    assert calls == []
