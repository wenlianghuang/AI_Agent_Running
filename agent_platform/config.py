"""Application configuration."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MCP_CONFIG_PATH = PROJECT_ROOT / "mcp_config.json"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# HuggingFace cache on external SSD (set before importing HF libraries)
EXTERNAL_SSD_PATH = os.getenv("EXTERNAL_SSD_PATH", "/Volumes/T7_SSD")
HF_CACHE_DIR = os.path.join(EXTERNAL_SSD_PATH, "huggingface_cache")
if os.path.exists(EXTERNAL_SSD_PATH):
    os.makedirs(HF_CACHE_DIR, exist_ok=True)
    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_CACHE_DIR, "transformers"))
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_CACHE_DIR, "hub"))

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.7"))
USE_GROQ_FIRST = os.getenv("USE_GROQ_FIRST", "false").lower() == "true"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "2048"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
OLLAMA_AGENT_TEMPERATURE = float(os.getenv("OLLAMA_AGENT_TEMPERATURE", "0"))
USE_OLLAMA = os.getenv("USE_OLLAMA", "true").lower() == "true"
USE_OLLAMA_FIRST = os.getenv("USE_OLLAMA_FIRST", "true").lower() == "true"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "2048"))
OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))

# MLX local fallback (used when cloud APIs run out of quota)
MLX_MODEL_ID = os.getenv(
    "MLX_MODEL_ID", "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
)
MLX_MAX_TOKENS = int(os.getenv("MLX_MAX_TOKENS", "2048"))
MLX_TEMPERATURE = float(os.getenv("MLX_TEMPERATURE", "0.7"))
USE_MLX_FALLBACK = os.getenv("USE_MLX_FALLBACK", "true").lower() == "true"

MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
USE_HARNESS = os.getenv("USE_HARNESS", "true").lower() == "true"
SESSIONS_DIR = PROJECT_ROOT / "sessions"
CONTEXT_WINDOW_TURNS = int(os.getenv("CONTEXT_WINDOW_TURNS", "6"))
VERIFY_RETRY_LIMIT = int(os.getenv("VERIFY_RETRY_LIMIT", "3"))

# Web search (Tavily)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "5"))

# GitHub MCP (remote server — fine-grained PAT recommended)
GITHUB_PAT = os.getenv("GITHUB_PAT", "")
GITHUB_MCP_URL = os.getenv(
    "GITHUB_MCP_URL",
    "https://api.githubcopilot.com/mcp/x/repos/readonly",
)

# Reference project path for optional presets
DEEP_AGENTIC_ROOT = Path(
    os.getenv("DEEP_AGENTIC_ROOT", "/Users/matthuang/Desktop/Deep_Agentic_AI_Tool")
)
