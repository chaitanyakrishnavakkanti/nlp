import logging

from config import settings

try:
    import google.generativeai as genai
except ImportError:  # Optional dependency when Gemini is disabled.
    genai = None

logger = logging.getLogger("nlpify")

class GeminiService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.model_name = settings.GEMINI_MODEL
        self.fallback_models = settings.GEMINI_FALLBACK_MODELS
        self.enabled = settings.USE_GEMINI and bool(self.api_key)
        self.model = None
        self.active_model_name = self.model_name

        if settings.USE_GEMINI and genai is None:
            logger.warning("Gemini is enabled in config but google-generativeai is not installed.")
            self.enabled = False
        
        if self.enabled:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(self.model_name)
                logger.info(f"Gemini Service initialized with model: {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini Service: {str(e)}")
                self.enabled = False
        else:
            logger.info("Gemini Service is disabled (missing API key or USE_GEMINI=false)")

    def _candidate_models(self):
        seen = set()
        for name in [self.model_name, *self.fallback_models]:
            if name and name not in seen:
                seen.add(name)
                yield name

    async def generate_content(self, prompt: str, system_role: str = "") -> str:
        if not self.enabled:
            return "Gemini Service is disabled."
            
        # Combine system role and prompt for Gemini
        full_prompt = f"System Role: {system_role}\n\nUser Input: {prompt}" if system_role else prompt
        last_error = None

        for candidate in self._candidate_models():
            try:
                response = genai.GenerativeModel(candidate).generate_content(full_prompt)
                self.active_model_name = candidate
                return response.text.strip()
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Gemini generation failed for {candidate}: {last_error}")

                quota_hit = "429" in last_error or "quota" in last_error.lower()
                if quota_hit:
                    continue
                return f"Gemini Error: {last_error}"

        logger.error(f"Gemini generation failed for all configured models: {last_error}")
        return f"Gemini Error: {last_error}"

    def is_available(self) -> bool:
        return self.enabled

    def get_active_model_name(self) -> str:
        return self.active_model_name

gemini_service = GeminiService()
