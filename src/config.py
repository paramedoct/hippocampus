from pathlib import Path

WEB_HOST = "0.0.0.0"
WEB_PORT = 8765
MEMORY_DB = Path("/var/lib/hippocampus/memory.sqlite3")
JOURNAL_DB = MEMORY_DB.with_name("journal.sqlite3")

OLLAMA_URL = "http://127.0.0.1:11434"
CHAT_MODEL = "lfm3:1.7b"
EMBEDDING_MODEL = "hf.co/LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0"
GENERATION_OPTIONS: dict[str, object] = {
    "temperature": 0.3,
    "top_k": 50,
    "repeat_penalty": 1.15,
    "repeat_last_n": -1,
}

# Saved recall settings from the web take precedence over these defaults.
MIN_SCORE = 0.55
MIN_GAP = 0.04
