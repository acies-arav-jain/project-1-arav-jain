from app.config import Settings
from app.main import main


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("APP_ENV", "test")
    settings = Settings(_env_file=None)
    assert settings.app_env == "test"
    assert settings.api_key.get_secret_value() == "test-key"


def test_settings_read_llm_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_KEY", "test-llm-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    settings = Settings(_env_file=None)

    assert settings.llm_api_key.get_secret_value() == "test-llm-key"
    assert settings.llm_model == "test-model"


def test_llm_complete_uses_configured_settings(monkeypatch):
    import app.llm
    from app.config import Settings
    from app.llm import LLMResult, complete

    settings = Settings(
        _env_file=None,
        api_key="test-key",
        llm_api_key="test-llm-key",
        llm_model="test-model",
    )
    monkeypatch.setattr(app.llm, "get_settings", lambda: settings)
    monkeypatch.setattr(
        app.llm,
        "_call_provider",
        lambda request, _settings: LLMResult(
            text=request["prompt"],
            input_tokens=1,
            output_tokens=1,
        ),
    )

    result = complete("Say Hello", use_cache=False)

    assert result.text == "Say Hello"


def test_main_runs(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    main()
