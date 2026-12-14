import sys
from types import ModuleType

import pytest

from src.agent import providers
from src.agent.providers import create_chat_model


def _provider_configuration_error():
    return getattr(providers, "ProviderConfigurationError", RuntimeError)


def test_auto_provider_without_hosted_credentials_uses_deterministic_mode(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    assert create_chat_model() is None


def test_none_provider_disables_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    assert create_chat_model() is None


@pytest.mark.parametrize(
    ("provider", "key_name"),
    [("gemini", "GOOGLE_API_KEY"), ("groq", "GROQ_API_KEY")],
)
def test_explicit_hosted_provider_requires_its_api_key(monkeypatch, provider, key_name):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    with pytest.raises(_provider_configuration_error()) as error:
        create_chat_model()

    assert key_name in str(error.value)
    assert "required" in str(error.value).lower()


def test_invalid_provider_name_raises_configuration_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    with pytest.raises(_provider_configuration_error(), match="LLM_PROVIDER"):
        create_chat_model()


def test_auto_provider_does_not_silently_switch_after_selected_initialization_fails(monkeypatch):
    captured = []
    gemini_module = ModuleType("langchain_google_genai")
    groq_module = ModuleType("langchain_groq")

    class BrokenGemini:
        def __init__(self, **kwargs):
            raise RuntimeError("Gemini initialization failed")

    class FakeGroq:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    gemini_module.ChatGoogleGenerativeAI = BrokenGemini
    groq_module.ChatGroq = FakeGroq
    monkeypatch.setitem(sys.modules, "langchain_google_genai", gemini_module)
    monkeypatch.setitem(sys.modules, "langchain_groq", groq_module)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")

    with pytest.raises(_provider_configuration_error(), match="Gemini"):
        create_chat_model()

    assert captured == []


def test_explicit_ollama_provider_constructs_local_model(monkeypatch):
    captured = {}
    fake_module = ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module.ChatOllama = FakeChatOllama
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    model = create_chat_model()

    assert isinstance(model, FakeChatOllama)
    assert captured == {
        "model": "qwen2.5:3b",
        "base_url": "http://localhost:11434",
        "temperature": 0,
    }


def test_provider_initialization_error_does_not_include_key(monkeypatch):
    fake_module = ModuleType("langchain_groq")

    class BrokenChatGroq:
        def __init__(self, **kwargs):
            raise RuntimeError("failed with gsk_hidden-value")

    fake_module.ChatGroq = BrokenChatGroq
    monkeypatch.setitem(sys.modules, "langchain_groq", fake_module)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_hidden-value")

    with pytest.raises(_provider_configuration_error()) as error:
        create_chat_model()

    assert "gsk_hidden-value" not in str(error.value)


def test_explicit_provider_rejects_empty_model_name(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setenv("GROQ_MODEL", " ")

    with pytest.raises(_provider_configuration_error(), match="GROQ_MODEL"):
        create_chat_model()


def test_groq_model_and_base_url_are_read_from_provider_environment(monkeypatch):
    captured = {}
    fake_module = ModuleType("langchain_groq")

    class FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module.ChatGroq = FakeChatGroq
    monkeypatch.setitem(sys.modules, "langchain_groq", fake_module)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-sent")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

    model = create_chat_model()

    assert isinstance(model, FakeChatGroq)
    assert captured["model"] == "openai/gpt-oss-20b"
    assert captured["base_url"] == "https://api.groq.com"
    assert captured["temperature"] == 0
