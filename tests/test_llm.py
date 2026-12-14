from types import SimpleNamespace

import anthropic

from app.config import Settings
from app.llm import _call_provider


def test_call_provider_uses_supported_message_parameters(monkeypatch):
    class FakeMessages:
        def create(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Hello")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    messages = FakeMessages()
    monkeypatch.setattr(
        anthropic,
        "Anthropic",
        lambda **_kwargs: SimpleNamespace(messages=messages),
    )
    settings = Settings(
        _env_file=None,
        api_key="test-key",
        llm_api_key="test-llm-key",
    )

    result = _call_provider(
        {
            "model": "test-model",
            "system": "Be concise.",
            "prompt": "Say Hello",
            "max_tokens": 16,
        },
        settings,
    )

    assert result.text == "Hello"
    assert messages.kwargs == {
        "model": "test-model",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Say Hello"}],
        "system": "Be concise.",
    }
