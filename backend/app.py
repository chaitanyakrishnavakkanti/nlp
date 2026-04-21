# app.py
import logging
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from config import settings
from services.agent_orchestrator import framework, get_ollama_status
from services.gemini_service import gemini_service

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("nlpify")

app = FastAPI(
    title=settings.APP_TITLE,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request Schemas ---

class HealthAssessmentInput(BaseModel):
    symptoms: str = ""
    medical_history: str = ""
    lifestyle: str = ""
    severity: int = 5
    duration: str = "Unknown"
    detail_level: str = "Standard"
    conversation_context: str = ""
    requested_follow_up: str = ""
    session_summary: str = Field(default="", description="Short running conversation summary")

# --- Endpoints ---

@app.get("/")
def read_root():
    return {
        "status": "online",
        "framework": "Clinical Assistant",
        "version": "1.0"
    }

@app.get("/health")
async def health_check():
    """
    Checks connection to Ollama/Gemini and basic system health
    """
    ollama_status = await get_ollama_status()
    return {
        "api_status": "online",
        "ollama": ollama_status,
        "gemini": {
            "enabled": gemini_service.is_available(),
            "model": gemini_service.get_active_model_name()
        },
        "hybrid_model": "active"
    }

@app.post("/assess-health")
async def assess_health(data: HealthAssessmentInput):
    """
    Triggers the Clinical Assistant Assessment
    """
    logger.info("Received Health Assessment Request...")
    start_time = time.time()
    
    input_payload = {
        "symptoms": data.symptoms,
        "medical_history": data.medical_history,
        "lifestyle": data.lifestyle,
        "severity": data.severity,
        "duration": data.duration,
        "detail_level": data.detail_level,
        "conversation_context": data.conversation_context,
        "requested_follow_up": data.requested_follow_up,
        "session_summary": data.session_summary,
    }
    
    try:
        result = await framework.run_framework(input_payload)

        if result.get("blocked"):
            return result
        
        elapsed = time.time() - start_time
        logger.info(f"Health Assessment Complete in {elapsed:.2f}s")
        
        result["metadata"] = {
            "processing_time": f"{elapsed:.2f}s",
            "engine": result.get("workflow", {}).get("engine", "Unknown"),
            "model": result.get("workflow", {}).get("model", "Unknown")
        }
        
        return result
    except Exception as e:
        logger.exception("Health Assessment Workflow Failed")
        raise HTTPException(status_code=500, detail=f"Framework error: {str(e)}")

# # To run locally: uvicorn app:app --reload
