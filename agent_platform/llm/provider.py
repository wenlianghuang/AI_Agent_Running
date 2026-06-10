"""LLM provider: Ollama -> Groq -> OpenAI -> MLX, with error fallback."""
from __future__ import annotations

import warnings
from typing import Any

from agent_platform.config import (
    GROQ_API_KEY,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    MLX_MAX_TOKENS,
    MLX_TEMPERATURE,
    OLLAMA_AGENT_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_MAX_TOKENS,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OPENAI_API_KEY,
    OPENAI_MAX_TOKENS,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    USE_GROQ_FIRST,
    USE_MLX_FALLBACK,
    USE_OLLAMA,
    USE_OLLAMA_FIRST,
)

_current_llm_type: str | None = None
_cloud_quota_exceeded = False
_groq_tool_call_failed = False

QUOTA_INDICATORS = (
    "quota",
    "rate limit",
    "rate_limit",
    "429",
    "insufficient",
    "exceeded",
    "limit reached",
    "billing",
    "credit",
    "usage limit",
    "tokens per day",
    "requests per day",
)

TOOL_CALL_FAILURE_INDICATORS = (
    "tool_use_failed",
    "failed to call a function",
    "invalid_request_error",
    "failed_generation",
)


def get_llm_type() -> str:
    return _current_llm_type or "unknown"


def is_using_local_llm() -> bool:
    return _current_llm_type in {"mlx", "ollama"} or _cloud_quota_exceeded


def cloud_quota_exceeded() -> bool:
    return _cloud_quota_exceeded


def is_quota_or_limit_error(error: Exception) -> bool:
    error_str = str(error).lower()
    return any(indicator in error_str for indicator in QUOTA_INDICATORS)


def is_tool_call_error(error: Exception) -> bool:
    error_str = str(error).lower()
    return any(indicator in error_str for indicator in TOOL_CALL_FAILURE_INDICATORS)


def _create_mlx_llm() -> Any:
    global _current_llm_type
    from agent_platform.llm.mlx_chat_model import MLXChatModel, load_mlx_model

    model, tokenizer = load_mlx_model()
    _current_llm_type = "mlx"
    return MLXChatModel(
        model=model,
        tokenizer=tokenizer,
        max_tokens=MLX_MAX_TOKENS,
        temperature=MLX_TEMPERATURE,
    )


def _create_ollama_llm(*, for_agent: bool = False):
    global _current_llm_type
    from langchain_ollama import ChatOllama

    _current_llm_type = "ollama"
    temperature = OLLAMA_AGENT_TEMPERATURE if for_agent else OLLAMA_TEMPERATURE
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        num_predict=OLLAMA_MAX_TOKENS,
        temperature=temperature,
    )


def _create_groq_llm():
    global _current_llm_type
    from langchain_groq import ChatGroq

    _current_llm_type = "groq"
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        max_tokens=GROQ_MAX_TOKENS,
        temperature=GROQ_TEMPERATURE,
    )


def _try_ollama(*, for_agent: bool = False) -> Any | None:
    if not USE_OLLAMA:
        return None
    try:
        print(f"Using Ollama ({OLLAMA_MODEL})")
        return _create_ollama_llm(for_agent=for_agent)
    except Exception as exc:
        print(f"Ollama init failed: {exc}")
        return None


def get_llm(*, allow_mlx: bool = True) -> Any:
    """
    Return a LangChain chat model.

    Default priority (agent platform): Ollama -> Groq -> OpenAI -> MLX
    Ollama Qwen2.5-Coder is preferred for reliable tool calling.
  Set allow_mlx=False for the tool-calling agent (MLX has no tool support).
    """
    global _current_llm_type, _groq_tool_call_failed

    if USE_OLLAMA_FIRST and USE_OLLAMA and not _groq_tool_call_failed:
        llm = _try_ollama()
        if llm is not None:
            return llm

    if USE_GROQ_FIRST and GROQ_API_KEY and not _cloud_quota_exceeded and not _groq_tool_call_failed:
        try:
            print("Using Groq API")
            return _create_groq_llm()
        except Exception as exc:
            print(f"Groq init failed: {exc}")

    if not USE_OLLAMA_FIRST and USE_OLLAMA:
        llm = _try_ollama()
        if llm is not None:
            return llm

    if GROQ_API_KEY and not _cloud_quota_exceeded and not _groq_tool_call_failed:
        try:
            print("Using Groq API (fallback)")
            return _create_groq_llm()
        except Exception as exc:
            print(f"Groq init failed: {exc}")

    if OPENAI_API_KEY and not _cloud_quota_exceeded:
        try:
            from langchain_openai import ChatOpenAI

            _current_llm_type = "openai"
            print(f"Using OpenAI ({OPENAI_MODEL})")
            return ChatOpenAI(
                api_key=OPENAI_API_KEY,
                model=OPENAI_MODEL,
                max_tokens=OPENAI_MAX_TOKENS,
                temperature=OPENAI_TEMPERATURE,
            )
        except Exception as exc:
            print(f"OpenAI init failed: {exc}")

    if allow_mlx and USE_MLX_FALLBACK:
        if _cloud_quota_exceeded or _groq_tool_call_failed:
            print("Switching to local MLX")
        else:
            print("Using local MLX model as fallback")
        return _create_mlx_llm()

    raise RuntimeError(
        "No LLM available. Start Ollama (qwen2.5-coder:7b), configure a cloud API key, "
        "or keep USE_MLX_FALLBACK=true."
    )


def get_agent_llm() -> Any:
    """LLM for the tool-calling agent; never MLX (no bind_tools support)."""
    global _current_llm_type, _groq_tool_call_failed

    if USE_OLLAMA_FIRST and USE_OLLAMA and not _groq_tool_call_failed:
        llm = _try_ollama(for_agent=True)
        if llm is not None:
            return llm

    if USE_GROQ_FIRST and GROQ_API_KEY and not _cloud_quota_exceeded and not _groq_tool_call_failed:
        try:
            print("Using Groq API")
            return _create_groq_llm()
        except Exception as exc:
            print(f"Groq init failed: {exc}")

    if not USE_OLLAMA_FIRST and USE_OLLAMA:
        llm = _try_ollama(for_agent=True)
        if llm is not None:
            return llm

    if GROQ_API_KEY and not _cloud_quota_exceeded and not _groq_tool_call_failed:
        try:
            print("Using Groq API (fallback)")
            return _create_groq_llm()
        except Exception as exc:
            print(f"Groq init failed: {exc}")

    if OPENAI_API_KEY and not _cloud_quota_exceeded:
        try:
            from langchain_openai import ChatOpenAI

            _current_llm_type = "openai"
            print(f"Using OpenAI ({OPENAI_MODEL})")
            return ChatOpenAI(
                api_key=OPENAI_API_KEY,
                model=OPENAI_MODEL,
                max_tokens=OPENAI_MAX_TOKENS,
                temperature=OPENAI_TEMPERATURE,
            )
        except Exception as exc:
            print(f"OpenAI init failed: {exc}")

    raise RuntimeError(
        "No agent LLM available. Start Ollama (qwen2.5-coder:7b) or configure Groq/OpenAI. "
        "MLX is not used for the agent because it cannot call tools."
    )


def handle_llm_error(error: Exception, *, allow_mlx: bool = True) -> Any | None:
    """
    Recover from quota limits or broken cloud tool-calling by switching to Ollama/MLX.
    """
    global _current_llm_type, _cloud_quota_exceeded, _groq_tool_call_failed

    quota_error = is_quota_or_limit_error(error)
    tool_error = is_tool_call_error(error)

    if not quota_error and not tool_error:
        return None

    if tool_error and _current_llm_type == "groq":
        _groq_tool_call_failed = True
        msg = "Groq tool calling failed — switching to Ollama/MLX for reliable tools"
        print(msg)
        warnings.warn(msg, UserWarning)

    if quota_error and not _cloud_quota_exceeded:
        _cloud_quota_exceeded = True
        msg = f"Cloud LLM quota/limit reached ({_current_llm_type}), falling back to local"
        print(msg)
        warnings.warn(msg, UserWarning)

    if USE_OLLAMA and _current_llm_type != "ollama":
        llm = _try_ollama(for_agent=not allow_mlx)
        if llm is not None:
            print(f"Switched to Ollama ({OLLAMA_MODEL}) after LLM error")
            return llm

    if allow_mlx and USE_MLX_FALLBACK and _current_llm_type != "mlx":
        print("Switching to MLX local model")
        return _create_mlx_llm()

    return None


def reset_llm_state() -> None:
    """Reset cached provider flags (mainly for tests)."""
    global _current_llm_type, _cloud_quota_exceeded, _groq_tool_call_failed
    _current_llm_type = None
    _cloud_quota_exceeded = False
    _groq_tool_call_failed = False
