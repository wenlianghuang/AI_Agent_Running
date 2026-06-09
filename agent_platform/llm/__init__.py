from .provider import (
    cloud_quota_exceeded,
    get_llm,
    get_llm_type,
    handle_llm_error,
    is_using_local_llm,
)

__all__ = [
    "get_llm",
    "get_llm_type",
    "handle_llm_error",
    "is_using_local_llm",
    "cloud_quota_exceeded",
]

# Lazy import for MLX wrapper
def __getattr__(name: str):
    if name in {"MLXChatModel", "load_mlx_model"}:
        from .mlx_chat_model import MLXChatModel, load_mlx_model

        return {"MLXChatModel": MLXChatModel, "load_mlx_model": load_mlx_model}[name]
    raise AttributeError(name)
