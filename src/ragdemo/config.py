"""全局配置：默认“本地离线可跑”，有 API Key 时自动切到真实大模型。"""
import os
from dataclasses import dataclass, field
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
EVAL_DIR = os.path.join(PROJECT_ROOT, "eval")


def _load_dotenv():
    """从项目根目录的 .env 读取 KEY=VALUE（若存在）。

    优先级：终端里已设置的环境变量 > .env。.env 已被 .gitignore 忽略，不会进 Git。
    """
    path = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


@dataclass
class Settings:
    data_dir: str = DATA_DIR
    model_dir: str = os.path.join(PROJECT_ROOT, ".models")   # 本地 bge 模型缓存目录
    chunk_size: int = 300          # 每个块的最大字符数（FastAPI 文档语料上网格评测最优）
    chunk_overlap: int = 30        # 相邻块重叠 10%
    top_k: int = 5                 # 检索返回的块数
    max_retries: int = 2           # LangGraph 校验不通过时的重试次数
    mode: str = "auto"             # auto | api | local
    temperature: float = 0.0

    # 对话模型（OpenAI 兼容接口都行：OpenAI / DeepSeek / 通义 / 硅基流动 ...）
    use_chat_api: bool = False
    chat_api_key: Optional[str] = None
    chat_base_url: Optional[str] = None
    chat_model: str = "gpt-4o-mini"

    # 向量模型（OpenAI 兼容 /embeddings；没配就用本地 hash embedding）
    use_embed_api: bool = False
    embed_api_key: Optional[str] = None
    embed_base_url: Optional[str] = None
    embed_model: str = "text-embedding-3-small"

    @classmethod
    def from_env(cls, mode: str = "auto", **overrides) -> "Settings":
        chat_key = _env("CHAT_API_KEY") or _env("OPENAI_API_KEY")
        embed_key = _env("EMBED_API_KEY") or _env("OPENAI_API_KEY")

        if mode == "api":
            if not chat_key:
                raise RuntimeError("mode=api 需要先设置环境变量 CHAT_API_KEY（或 OPENAI_API_KEY）")
            use_chat = True
            use_embed = bool(embed_key)
        elif mode == "local":
            use_chat = False
            use_embed = False
        else:  # auto
            use_chat = bool(chat_key)
            use_embed = bool(embed_key)

        s = cls(
            mode=mode,
            use_chat_api=use_chat,
            chat_api_key=chat_key,
            chat_base_url=_env("CHAT_BASE_URL"),
            chat_model=_env("CHAT_MODEL", "gpt-4o-mini"),
            use_embed_api=use_embed,
            embed_api_key=embed_key,
            embed_base_url=_env("EMBED_BASE_URL") or _env("CHAT_BASE_URL"),
            embed_model=_env("EMBED_MODEL", "text-embedding-3-small"),
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    @property
    def label(self) -> str:
        return (f"chunk={self.chunk_size}/{self.chunk_overlap} top_k={self.top_k} "
                f"llm={'api:' + self.chat_model if self.use_chat_api else 'local:extractive'} "
                f"embed={'api:' + self.embed_model if self.use_embed_api else 'local:auto'}")
