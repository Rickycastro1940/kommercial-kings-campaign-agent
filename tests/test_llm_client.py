from types import SimpleNamespace

import pytest

from agent.llm import OpenAICompatibleClient


def fake_response(content=None, calls=()):
    tool_calls = [SimpleNamespace(id=i, function=SimpleNamespace(name=n, arguments=a)) for i, n, a in calls]
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeCompletions:
    def __init__(self, response):
        self.response, self.kwargs = response, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def client_with(monkeypatch, response):
    pytest.importorskip("openai")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    client = OpenAICompatibleClient(provider="groq")
    completions = FakeCompletions(response)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_parses_tool_calls(monkeypatch):
    client, completions = client_with(monkeypatch, fake_response(calls=[("c1", "list_services", '{"category":"x"}')]))
    turn = client.complete([{"role": "user", "content": "x"}], [{"type": "function"}])
    assert turn.tool_calls[0].name == "list_services" and turn.tool_calls[0].arguments == {"category": "x"}
    assert completions.kwargs["model"] == "llama-3.3-70b-versatile" and completions.kwargs["temperature"] == 0


def test_malformed_arguments_are_kept_for_the_validator(monkeypatch):
    client, _ = client_with(monkeypatch, fake_response(calls=[("c1", "list_services", "{not json")]))
    assert client.complete([], []).tool_calls[0].arguments == {"_raw": "{not json"}


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        OpenAICompatibleClient(provider="groq")


def test_key_is_loaded_from_dotenv_file(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text('# comment\nexport GROQ_API_KEY="gsk_test123"\n')
    client = OpenAICompatibleClient(provider="groq")
    assert client.name == "groq:llama-3.3-70b-versatile"
    import os
    assert os.environ["GROQ_API_KEY"] == "gsk_test123"
    monkeypatch.delenv("GROQ_API_KEY")
