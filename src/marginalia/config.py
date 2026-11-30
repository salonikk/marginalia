import os

DATABASE_URL = os.environ.get(
    "MARGINALIA_DATABASE_URL", "postgresql://marginalia:marginalia@localhost:5433/marginalia"
)
EMBED_MODEL = os.environ.get("MARGINALIA_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
LLM_MODEL = os.environ.get("MARGINALIA_LLM_MODEL", "claude-haiku-5-5")
