import os
from pathlib import Path

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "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")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
DATA_DIR = Path("./agents_data")
DATA_DIR.mkdir(exist_ok=True)
AGENTS = ["dev", "qa", "devops"]
EMBED_DIM = 1536
