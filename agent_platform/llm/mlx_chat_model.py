"""MLX model wrapper for LangChain (lazy-loaded)."""
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_platform.config import MLX_MAX_TOKENS, MLX_MODEL_ID, MLX_TEMPERATURE

IM_START = "<|im_start|>"
IM_END = "<|" + "im_end|>"

_mlx_model = None
_mlx_tokenizer = None


def load_mlx_model():
    """Load MLX model once and reuse."""
    global _mlx_model, _mlx_tokenizer
    if _mlx_model is None or _mlx_tokenizer is None:
        import mlx.core as mx  # noqa: F401
        from mlx_lm import load

        print(f"Loading MLX model {MLX_MODEL_ID}...")
        _mlx_model, _mlx_tokenizer = load(MLX_MODEL_ID)
        print("MLX model ready.")
    return _mlx_model, _mlx_tokenizer


class MLXChatModel(BaseChatModel):
    model: Any = None
    tokenizer: Any = None
    max_tokens: int = MLX_MAX_TOKENS
    temperature: float = MLX_TEMPERATURE

    def __init__(
        self,
        model,
        tokenizer,
        max_tokens: int = MLX_MAX_TOKENS,
        temperature: float = MLX_TEMPERATURE,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def _llm_type(self) -> str:
        return "mlx"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        import mlx.core as mx
        from mlx_lm import generate as mlx_generate

        formatted_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted_messages.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                formatted_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                formatted_messages.append({"role": "assistant", "content": msg.content})

        try:
            prompt = self.tokenizer.apply_chat_template(
                formatted_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prompt_parts = []
            for msg in formatted_messages:
                role = msg["role"]
                content = msg["content"]
                prompt_parts.append(f"{IM_START}{role}\n{content}{IM_END}")
            prompt_parts.append(f"{IM_START}assistant\n")
            prompt = "\n".join(prompt_parts)

        try:
            response_text = mlx_generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=self.max_tokens,
                verbose=False,
            )
        except Exception as exc:
            print(f"MLX generate failed, using token loop: {exc}")
            tokens = mx.array(self.tokenizer.encode(prompt))
            generated_tokens = []
            for _ in range(self.max_tokens):
                logits = self.model(tokens[None, :])[0, -1, :]
                next_token = int(mx.argmax(logits).item())
                if next_token == self.tokenizer.eos_token_id:
                    break
                generated_tokens.append(next_token)
                tokens = mx.concatenate([tokens, mx.array([next_token])])
            response_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        response_text = response_text.strip().replace(IM_END, "").replace(IM_START, "")
        message = AIMessage(content=response_text.strip())
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: List[Any], **kwargs: Any):
        self._tools = tools
        return self
