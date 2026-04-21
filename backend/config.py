import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    def __init__(self):
        self.APP_TITLE = "Clinical Assistant"
        self.APP_DESCRIPTION = "A simple clinical assistant powered by Ollama."
        self.APP_VERSION = "1.0"
        self.OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma:2b")
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
        self.GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-flash-latest")
        self.GEMINI_FALLBACK_MODELS = [
            item.strip()
            for item in os.getenv(
                "GEMINI_FALLBACK_MODELS",
                "models/gemini-flash-lite-latest,models/gemini-2.5-flash",
            ).split(",")
            if item.strip()
        ]
        self.USE_GEMINI = os.getenv("USE_GEMINI", "false").lower() == "true"


settings = Settings()
