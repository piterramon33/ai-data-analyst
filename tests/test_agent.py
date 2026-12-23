"""Agent loop tests driven by a scripted fake client: no API key or network."""

from types import SimpleNamespace as NS

import pytest

from analyst.agent import AnalystAgent, DoneEvent, TextEvent, ToolCallEvent, ToolResultEvent


def text(value):
    return NS(type="text", text=value)


def tool_use(id, name, **input):
    return NS(type="tool_use", id=id, name=name, input=input)


def response(*content, stop_reason="end_turn"):
    usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return NS(content=list(content), stop_reason=stop_reason, usage=usage)


class FakeClient:
    """Returns scripted responses and records each request it receives."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **params):
        # Snapshot the history: the agent keeps appending to the same list.
        self.requests.append({**params, "messages": list(params["messages"])})
        return self.responses.pop(0)


@pytest.fixture
def make_agent(source):
    agents = []

    def make(*responses, **kwargs):
        agent = AnalystAgent(source, client=FakeClient(*responses), **kwargs)
        agents.append(agent)
        return agent

    yield make
    for agent in agents:
        agent.close()


def test_tool_call_then_answer(make_agent):
    agent = make_agent(
        response(
            tool_use("t1", "run_sql", sql="SELECT sum(amount) AS total FROM sales", purpose="total"),
            stop_reason="tool_use",
        ),
        response(text("Total sales are 650.")),
    )
    events = list(agent.ask("What are total sales?"))

    assert [type(e) for e in events] == [ToolCallEvent, ToolResultEvent, TextEvent, DoneEvent]
    assert events[1].outcome.artifacts["df"]["total"][0] == 650
    done = events[-1]
    assert (done.answer, done.stop_reason, done.steps, done.error) == ("Total sales are 650.", "end_turn", 2, None)
    assert done.usage["input_tokens"] == 20

    # The second request carries the tool result back, matched by id.
    second = agent.client.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    result = second[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1"
    assert "650" in result["content"] and "is_error" not in result


def test_request_shape(make_agent):
    agent = make_agent(response(text("hi")))
    list(agent.ask("hello"))
    request = agent.client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"] == {"effort": "medium"}
    assert request["fallbacks"] == "default" and request["betas"] == ["server-side-fallback-2026-07-01"]
    assert "tool_choice" not in request and "thinking" not in request and "temperature" not in request
    assert "sales" in request["system"][1]["text"]
    assert {t["name"] for t in request["tools"]} == {"run_sql", "run_python", "create_chart"}


def test_fallbacks_can_be_turned_off(make_agent):
    agent = make_agent(response(text("hi")), use_fallbacks=False)
    list(agent.ask("hello"))
    assert "fallbacks" not in agent.client.requests[0] and "betas" not in agent.client.requests[0]


def test_parallel_tool_results_share_one_message_and_errors_are_flagged(make_agent):
    agent = make_agent(
        response(
            tool_use("a", "run_sql", sql="SELECT count(*) AS n FROM sales", purpose="count"),
            tool_use("b", "run_sql", sql="SELECT missing FROM sales", purpose="oops"),
            stop_reason="tool_use",
        ),
        response(text("done")),
    )
    list(agent.ask("q"))
    results = agent.client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert "is_error" not in results[0]
    assert results[1]["is_error"] is True


def test_history_is_append_only_across_questions(make_agent):
    agent = make_agent(response(text("first")), response(text("second")))
    list(agent.ask("one"))
    list(agent.ask("two"))
    history = agent.client.requests[1]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    assert history[1]["content"][0].text == "first"


def test_step_limit(make_agent):
    loop = [
        response(tool_use(f"t{i}", "run_sql", sql="SELECT 1 AS x", purpose="x"), stop_reason="tool_use")
        for i in range(5)
    ]
    agent = make_agent(*loop, max_steps=3)
    done = list(agent.ask("q"))[-1]
    assert done.stop_reason == "step_limit" and done.steps == 3
    assert "3 steps" in done.error
    assert agent.messages[-1]["role"] == "user"  # every tool call was answered


def test_refusal(make_agent):
    agent = make_agent(response(stop_reason="refusal"))
    done = list(agent.ask("q"))[-1]
    assert done.stop_reason == "refusal" and "declined" in done.error
    # No empty assistant turn is kept, so the next question still sends a valid history.
    assert [m["role"] for m in agent.messages] == ["user"]


def test_max_tokens_mid_tool_call_does_not_run_the_tool(make_agent):
    agent = make_agent(response(tool_use("t1", "run_sql", sql="SELECT", purpose=""), stop_reason="max_tokens"))
    events = list(agent.ask("q"))
    outcome = next(e for e in events if isinstance(e, ToolResultEvent)).outcome
    assert outcome.is_error and "cut off" in outcome.content
    assert events[-1].stop_reason == "max_tokens"
    assert agent.messages[-1]["content"][0]["is_error"] is True
    assert agent.store.handles() == []


def test_missing_credentials_give_a_clear_message(make_agent):
    agent = make_agent()

    def no_credentials(**_):
        raise TypeError("Could not resolve authentication method. Expected one of api_key, auth_token...")

    agent.client.create = no_credentials
    done = list(agent.ask("q"))[-1]
    assert done.stop_reason == "api_error"
    assert "ant auth login" in done.error and "ANTHROPIC_API_KEY" in done.error


def test_pause_turn_resumes(make_agent):
    agent = make_agent(response(text("working"), stop_reason="pause_turn"), response(text("answer")))
    done = list(agent.ask("q"))[-1]
    assert done.answer == "answer" and done.steps == 2
