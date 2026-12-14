import logging
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class ProviderConfigurationError(RuntimeError):
    """Raised when an explicitly selected chat provider cannot be configured."""


def _redact_secrets(message: str) -> str:
    for name in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return re.sub(r"\b(?:gsk_|AIza)[A-Za-z0-9_-]+\b", "[REDACTED]", message)


def _model_name(variable: str, default: str) -> str:
    value = os.getenv(variable, default).strip()
    if not value:
        raise ProviderConfigurationError(f"{variable} must contain a model name.")
    return value


def _groq_base_url() -> str:
    base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com").rstrip("/")
    api_path = "/openai/v1"
    if base_url.endswith(api_path):
        logger.warning(
            "GROQ_BASE_URL includes /openai/v1; removing the API path because the Groq client adds it."
        )
        while base_url.endswith(api_path):
            base_url = base_url[:-len(api_path)]
    try:
        parsed = urlsplit(base_url)
        valid = parsed.scheme == "https" and bool(parsed.hostname)
        valid = valid and parsed.port in (None, 443)
    except ValueError:
        valid = False
    if not valid:
        raise ProviderConfigurationError(
            "GROQ_BASE_URL must be an HTTPS origin without a custom port."
        )
    return base_url


def _construct(provider: str, constructor, **kwargs):
    try:
        return constructor(**kwargs)
    except (ImportError, TypeError, ValueError, RuntimeError) as exc:
        detail = _redact_secrets(str(exc))
        logger.error(
            "%s model initialization failed (%s): %s",
            provider,
            type(exc).__name__,
            detail,
        )
        raise ProviderConfigurationError(
            f"{provider} model initialization failed ({type(exc).__name__}): {detail}"
        ) from exc


def create_chat_model():
    selection = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    allowed = {"auto", "gemini", "groq", "ollama", "none"}
    if selection not in allowed:
        raise ProviderConfigurationError(
            "LLM_PROVIDER must be auto, gemini, groq, ollama, or none."
        )
    if selection == "none":
        return None

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    provider = selection
    if provider == "auto":
        provider = "gemini" if google_key else "groq" if groq_key else "none"
        if provider == "none":
            return None

    if provider == "gemini":
        if not google_key:
            raise ProviderConfigurationError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER=gemini."
            )
        model_name = _model_name("GEMINI_MODEL", "gemini-2.0-flash")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ProviderConfigurationError(
                "Gemini support is unavailable; install langchain-google-genai."
            ) from exc
        return _construct(
            "Gemini",
            ChatGoogleGenerativeAI,
            model=model_name,
            temperature=0,
        )

    if provider == "groq":
        if not groq_key:
            raise ProviderConfigurationError(
                "GROQ_API_KEY is required when LLM_PROVIDER=groq."
            )
        model_name = _model_name("GROQ_MODEL", "openai/gpt-oss-20b")
        base_url = _groq_base_url()
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise ProviderConfigurationError(
                "Groq support is unavailable; install langchain-groq."
            ) from exc
        return _construct(
            "Groq",
            ChatGroq,
            model=model_name,
            api_key=groq_key,
            base_url=base_url,
            temperature=0,
        )

    if provider == "ollama":
        model_name = _model_name("OLLAMA_MODEL", "qwen2.5:3b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        try:
            parsed = urlsplit(base_url)
            valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        except ValueError:
            valid = False
        if not valid:
            raise ProviderConfigurationError(
                "OLLAMA_BASE_URL must be an HTTP or HTTPS URL with a host."
            )
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ProviderConfigurationError(
                "Ollama support is unavailable; install langchain-ollama."
            ) from exc
        return _construct(
            "Ollama",
            ChatOllama,
            model=model_name,
            base_url=base_url,
            temperature=0,
        )

    return None
