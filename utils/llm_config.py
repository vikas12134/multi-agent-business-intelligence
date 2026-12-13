"""LLM configuration loading, API key validation, and LangChain model initialization."""

import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sys
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 2

SUPPORTED_PROVIDERS: tuple[str, ...] = ("openai",)

PLACEHOLDER_KEY_PATTERNS: frozenset[str] = frozenset(
    {
        "your_openai_api_key_here",
        "your-openai-api-key-here",
        "your_api_key_here",
        "your-api-key",
        "replace_me",
        "changeme",
        "none",
        "null",
    }
)


@dataclass(frozen=True)
class LLMConfig:
    """Validated configuration settings for initializing a chat LLM."""

    provider: str
    model: str
    temperature: float
    api_key: str = field(repr=False)
    max_tokens: int | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES


def mask_api_key(api_key: str) -> str:
    """Return a masked representation of an API key safe for logs and summaries."""
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


def _sanitize_error_message(message: str, api_key: str | None = None) -> str:
    """Scrub any API key material from an exception or status message."""
    sanitized = message
    if api_key and api_key.strip():
        sanitized = sanitized.replace(api_key.strip(), "[REDACTED]")
    sanitized = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", sanitized)
    return sanitized


def _parse_float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    """Read and range-check a float environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Environment variable '{name}' must be a valid number (got '{raw}')."
        ) from exc
    if not (min_val <= value <= max_val):
        raise ValueError(
            f"Environment variable '{name}' must be between {min_val} and {max_val} (got {value})."
        )
    return value


def _parse_optional_positive_int_env(name: str) -> int | None:
    """Read an optional positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Environment variable '{name}' must be an integer (got '{raw}')."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"Environment variable '{name}' must be greater than 0 (got {value})."
        )
    return value


def _parse_non_negative_int_env(name: str, default: int) -> int:
    """Read a non-negative integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Environment variable '{name}' must be an integer (got '{raw}')."
        ) from exc
    if value < 0:
        raise ValueError(
            f"Environment variable '{name}' cannot be negative (got {value})."
        )
    return value


def _validate_api_key(raw_key: str | None, env_var_name: str) -> str:
    """Validate that an API key is present and not an unedited placeholder."""
    if raw_key is None or not raw_key.strip():
        raise ValueError(
            f"Missing required environment variable '{env_var_name}'. "
            "Copy '.env.example' to '.env' and set a valid API key."
        )

    cleaned = raw_key.strip()
    lowered = cleaned.lower()
    if lowered in PLACEHOLDER_KEY_PATTERNS or lowered.startswith("your_"):
        raise ValueError(
            f"Environment variable '{env_var_name}' is still set to a placeholder value. "
            "Update '.env' with a valid API key."
        )
    if len(cleaned) < 10:
        raise ValueError(
            f"Environment variable '{env_var_name}' appears invalid (too short)."
        )
    return cleaned


def load_llm_config(
    env_path: Path | str | None = None,
    *,
    override: bool = False,
) -> LLMConfig:
    """Load and validate LLM configuration from environment variables and ``.env``."""
    dotenv_target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if dotenv_target.exists() and dotenv_target.is_file():
        load_dotenv(dotenv_path=dotenv_target, override=override)

    provider = (os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported provider(s): {supported}."
        )

    model = (os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()
    if not model:
        raise ValueError("Environment variable 'LLM_MODEL' cannot be empty.")

    temperature = _parse_float_env(
        "LLM_TEMPERATURE", DEFAULT_TEMPERATURE, min_val=0.0, max_val=2.0
    )
    max_tokens = _parse_optional_positive_int_env("LLM_MAX_TOKENS")
    timeout = _parse_float_env("LLM_TIMEOUT", DEFAULT_TIMEOUT, min_val=1.0, max_val=600.0)
    max_retries = _parse_non_negative_int_env("LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)

    api_key = _validate_api_key(os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY")

    return LLMConfig(
        provider=provider,
        model=model,
        temperature=temperature,
        api_key=api_key,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=max_retries,
    )


def initialize_llm(
    config: LLMConfig | None = None,
    *,
    env_path: Path | str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Initialize and return a reusable LangChain chat model instance."""
    active_config = config if config is not None else load_llm_config(env_path=env_path)

    selected_model = model.strip() if model is not None else active_config.model
    if not selected_model:
        raise ValueError("Model name cannot be empty.")

    selected_temp = (
        float(temperature) if temperature is not None else active_config.temperature
    )
    if not (0.0 <= selected_temp <= 2.0):
        raise ValueError(
            f"Temperature must be between 0.0 and 2.0 (got {selected_temp})."
        )

    if active_config.provider != "openai":
        raise ValueError(
            f"Unsupported LLM provider '{active_config.provider}'."
        )

    init_kwargs: dict[str, Any] = {
        "model": selected_model,
        "temperature": selected_temp,
        "api_key": SecretStr(active_config.api_key),
        "timeout": active_config.timeout,
        "max_retries": active_config.max_retries,
    }
    if active_config.max_tokens is not None:
        init_kwargs["max_tokens"] = active_config.max_tokens

    try:
        return ChatOpenAI(**init_kwargs)
    except Exception as exc:
        safe_detail = _sanitize_error_message(str(exc), active_config.api_key)
        raise RuntimeError(
            f"Failed to initialize '{active_config.provider}' chat model "
            f"'{selected_model}': {safe_detail}"
        ) from exc


def validate_llm_setup(
    env_path: Path | str | None = None,
    *,
    test_invoke: bool = False,
    prompt: str = "Respond with 'OK' to confirm connectivity.",
) -> dict[str, Any]:
    """Validate configuration loading, API key presence, and model initialization."""
    config = load_llm_config(env_path=env_path)
    llm = initialize_llm(config=config)

    result: dict[str, Any] = {
        "provider": config.provider,
        "model": config.model,
        "temperature": config.temperature,
        "api_key_masked": mask_api_key(config.api_key),
        "initialized": True,
        "invoked": False,
        "response_preview": None,
    }

    if test_invoke:
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", str(response))
            result["invoked"] = True
            result["response_preview"] = str(content).strip()[:200]
        except Exception as exc:
            safe_detail = _sanitize_error_message(str(exc), config.api_key)
            raise RuntimeError(
                f"LLM test invocation failed for model '{config.model}': {safe_detail}"
            ) from exc

    return result


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone configuration validation."""
    parser = argparse.ArgumentParser(
        description="Validate LLM configuration and optional model connectivity."
    )
    parser.add_argument(
        "--invoke",
        action="store_true",
        help="Perform a live test prompt invocation after initializing the chat model.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to a .env file (defaults to project root .env).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to verify LLM configuration without modifying main ingestion."""
    args = _parse_cli_args(argv)
    try:
        summary = validate_llm_setup(
            env_path=args.env_file,
            test_invoke=args.invoke,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"LLM configuration validation failed: {exc}", file=sys.stderr)
        return 1

    print("LLM Configuration Validation Passed:")
    print(f"  - Provider      : {summary['provider']}")
    print(f"  - Model         : {summary['model']}")
    print(f"  - Temperature   : {summary['temperature']}")
    print(f"  - API Key       : {summary['api_key_masked']}")
    print(f"  - Initialized   : {summary['initialized']}")
    if summary["invoked"]:
        print(f"  - Test Response : {summary['response_preview']}")
    else:
        print("  - Live Invoke   : skipped (pass --invoke to test live API call)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
