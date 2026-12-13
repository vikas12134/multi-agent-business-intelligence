"""Unit and validation tests for LLM configuration and LangChain initialization."""

from pathlib import Path
from types import SimpleNamespace

from langchain_openai import ChatOpenAI
import pytest

from utils.llm_config import (
    LLMConfig,
    initialize_llm,
    load_llm_config,
    mask_api_key,
    validate_llm_setup,
)


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear LLM-related environment variables for isolated tests."""
    for key in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_TOKENS",
        "LLM_TIMEOUT",
        "LLM_MAX_RETRIES",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_llm_config_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .env configuration loading and secret masking."""
    _clear_llm_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PROVIDER=openai",
                "LLM_MODEL=gpt-4o-mini",
                "LLM_TEMPERATURE=0.2",
                "LLM_MAX_TOKENS=512",
                "OPENAI_API_KEY=sk-test-fake-key-1234567890",
            ]
        ),
        encoding="utf-8",
    )

    config = load_llm_config(env_path=env_file, override=True)
    assert isinstance(config, LLMConfig)
    assert config.provider == "openai"
    assert config.model == "gpt-4o-mini"
    assert config.temperature == 0.2
    assert config.max_tokens == 512
    assert "sk-test-fake-key-1234567890" not in repr(config)
    assert mask_api_key(config.api_key) == "sk-...7890"


@pytest.mark.parametrize(
    "api_key_line",
    [
        "",
        "OPENAI_API_KEY=",
        "OPENAI_API_KEY=your_openai_api_key_here",
        "OPENAI_API_KEY=short",
    ],
)
def test_missing_or_placeholder_api_key_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key_line: str
) -> None:
    """Ensure missing or placeholder API keys raise descriptive ValueErrors."""
    _clear_llm_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(f"LLM_PROVIDER=openai\n{api_key_line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_llm_config(env_path=env_file, override=True)


def test_invalid_provider_and_temperature_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unsupported providers and out-of-range temperatures fail validation."""
    _clear_llm_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=unsupported_vendor\nOPENAI_API_KEY=sk-test-fake-key-1234567890\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        load_llm_config(env_path=env_file, override=True)

    env_file.write_text(
        "LLM_PROVIDER=openai\nLLM_TEMPERATURE=3.5\nOPENAI_API_KEY=sk-test-fake-key-1234567890\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LLM_TEMPERATURE"):
        load_llm_config(env_path=env_file, override=True)


def test_initialize_llm_returns_chat_openai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm initialize_llm builds a reusable ChatOpenAI instance."""
    _clear_llm_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai\nLLM_MODEL=gpt-4o-mini\nLLM_TEMPERATURE=0.0\n"
        "OPENAI_API_KEY=sk-test-fake-key-1234567890\n",
        encoding="utf-8",
    )

    llm = initialize_llm(env_path=env_file)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-4o-mini"
    assert llm.temperature == 0.0


def test_validate_llm_setup_without_and_with_invoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate setup flow without network calls and with mocked invocation."""
    _clear_llm_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai\nLLM_MODEL=gpt-4o-mini\nLLM_TEMPERATURE=0.0\n"
        "OPENAI_API_KEY=sk-test-fake-key-1234567890\n",
        encoding="utf-8",
    )

    summary = validate_llm_setup(env_path=env_file, test_invoke=False)
    assert summary["initialized"] is True
    assert summary["invoked"] is False
    assert summary["api_key_masked"] == "sk-...7890"

    monkeypatch.setattr(
        ChatOpenAI,
        "invoke",
        lambda self, _prompt: SimpleNamespace(content="OK"),
    )
    summary_invoked = validate_llm_setup(env_path=env_file, test_invoke=True)
    assert summary_invoked["invoked"] is True
    assert summary_invoked["response_preview"] == "OK"


def test_error_messages_do_not_leak_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure initialization errors redact the API key."""
    _clear_llm_env(monkeypatch)
    secret = "sk-super-secret-value-987654321"
    config = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        temperature=0.0,
        api_key=secret,
    )

    def _fail_init(*_args, **_kwargs):
        raise RuntimeError(f"Auth failed for key {secret}")

    monkeypatch.setattr("utils.llm_config.ChatOpenAI", _fail_init)
    with pytest.raises(RuntimeError) as exc_info:
        initialize_llm(config=config)
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
