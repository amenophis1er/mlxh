import json

from mlxh import responses_compat as oresp


def test_string_input_and_instructions():
    oai = oresp.to_openai_body({"instructions": "be brief", "input": "hi",
                                "max_output_tokens": 50})
    assert oai["messages"][0] == {"role": "system", "content": "be brief"}
    assert oai["messages"][1] == {"role": "user", "content": "hi"}
    assert oai["max_tokens"] == 50


def test_message_items_and_second_system_demoted():
    body = {"instructions": "sys", "input": [
        {"type": "message", "role": "system",
         "content": [{"type": "input_text", "text": "reminder"}]},
        {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "q"},
                     {"type": "input_image", "image_url": "data:image/png;base64,QQ=="}]},
    ]}
    msgs = oresp.to_openai_body(body)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "user"]
    parts = msgs[2]["content"]
    assert parts[0] == {"type": "text", "text": "q"}
    assert parts[1]["image_url"]["url"].startswith("data:image/png")


def test_function_call_round_trip():
    body = {"tools": [{"type": "function", "name": "get_weather",
                       "description": "w", "parameters": {"type": "object"}}],
            "input": [
                {"type": "message", "role": "user", "content": "weather?"},
                {"type": "function_call", "call_id": "call_1",
                 "name": "get_weather", "arguments": '{"city": "Paris"}'},
                {"type": "function_call_output", "call_id": "call_1",
                 "output": "22C"},
            ]}
    oai = oresp.to_openai_body(body)
    assert oai["tools"][0]["function"]["name"] == "get_weather"
    assert oai["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
    assert oai["messages"][2] == {"role": "tool", "tool_call_id": "call_1", "content": "22C"}


def test_output_items_and_response_object():
    calls = [{"id": "call_a", "type": "function",
              "function": {"name": "f", "arguments": '{"x":1}'}}]
    items = oresp.output_items("hello", calls)
    assert items[0]["type"] == "message"
    assert items[0]["content"][0]["text"] == "hello"
    assert items[1]["type"] == "function_call"
    assert items[1]["call_id"] == "call_a" and items[1]["name"] == "f"
    resp = oresp.response_object("resp_1", "m", items, oresp.usage_of(10, 5))
    assert resp["status"] == "completed"
    assert resp["usage"]["total_tokens"] == 15


def test_developer_role_normalized():
    body = {"input": [
        {"type": "message", "role": "developer",
         "content": [{"type": "input_text", "text": "rules"}]},
        {"type": "message", "role": "user", "content": "hi"},
        {"type": "message", "role": "developer",
         "content": [{"type": "input_text", "text": "reminder"}]},
        {"type": "message", "role": "critic", "content": "??"},
    ]}
    msgs = oresp.to_openai_body(body)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "user", "user"]


def test_instructions_plus_developer_single_leading_system():
    body = {"instructions": "top", "input": [
        {"type": "message", "role": "developer", "content": "rules"}]}
    msgs = oresp.to_openai_body(body)["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_a_tool_output_keeps_its_images():
    body = {"input": [{"type": "function_call_output", "call_id": "call_1", "output": [
        {"type": "input_text", "text": "screenshot"},
        {"type": "input_image", "image_url": "data:image/png;base64,QQ=="}]}]}
    assert oresp.to_openai_body(body)["messages"] == [{"role": "tool", "tool_call_id": "call_1", "content": [
        {"type": "text", "text": "screenshot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}]}]


def test_a_tool_output_without_images_is_text_as_before():
    for output, expected in [
        ("22C", "22C"),
        ({"temp": 22}, '{"temp": 22}'),
        ([{"type": "input_text", "text": "a"}], '[{"type": "input_text", "text": "a"}]'),
        (["input_image"], '["input_image"]'),
    ]:
        body = {"input": [{"type": "function_call_output", "call_id": "c", "output": output}]}
        assert oresp.to_openai_body(body)["messages"] == [
            {"role": "tool", "tool_call_id": "c", "content": expected}]


def test_a_tool_output_that_names_no_call_is_sent_without_one():
    for item in ({"type": "function_call_output", "output": "22C"},
                 {"type": "function_call_output", "call_id": "", "output": "22C"},
                 {"type": "function_call_output", "call_id": None, "output": "22C"}):
        assert oresp.to_openai_body({"input": [item]})["messages"] == [
            {"role": "tool", "content": "22C"}]
