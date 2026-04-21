import logging

import httpx

from config import settings
from services.agents import AGENT_DEFINITIONS
from services.hybrid_inference import hybrid_medical_model
from services.gemini_service import gemini_service

logger = logging.getLogger("nlpify")


OLLAMA_BASE_URL = settings.OLLAMA_URL
OLLAMA_MODEL = settings.OLLAMA_MODEL

MEDICAL_CLASSIFIER_SYSTEM_ROLE = (
    "You are a strict medical-domain gatekeeper. "
    "Answer with only MEDICAL or NON_MEDICAL. "
    "Return MEDICAL only when the request is clearly about symptoms, diseases, treatment, "
    "medicines, diagnosis, health, wellness, clinical follow-up, or healthcare guidance."
)

MEDICAL_KEYWORDS = {
    "symptom", "symptoms", "pain", "fever", "cough", "cold", "flu", "headache",
    "migraine", "vomit", "vomiting", "nausea", "rash", "itching", "dizziness",
    "diabetes", "bp", "blood pressure", "asthma", "infection", "medicine",
    "tablet", "dose", "doctor", "hospital", "health", "medical", "clinical",
    "chest pain", "breathing", "shortness of breath", "allergy", "injury",
    "stomach", "abdomen", "throat", "body ache", "weakness", "fatigue",
}

RED_FLAG_TERMS = [
    "chest pain",
    "difficulty breathing",
    "shortness of breath",
    "breathlessness",
    "confusion",
    "fainting",
    "unconscious",
    "severe headache",
    "high fever",
    "severe dehydration",
]

SYMPTOM_CHIP_KEYWORDS = [
    "fever", "cough", "cold", "headache", "dizziness", "nausea",
    "vomiting", "chest pain", "breathing", "shortness of breath",
    "rash", "fatigue", "weakness", "stomach pain", "sore throat",
]

async def get_ollama_status():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            available_models = [model.get("name", "") for model in models if model.get("name")]
            return {
                "reachable": True,
                "configured_model": OLLAMA_MODEL,
                "available_models": available_models,
                "configured_model_available": OLLAMA_MODEL in available_models,
            }
    except Exception as exc:
        return {
            "reachable": False,
            "configured_model": OLLAMA_MODEL,
            "available_models": [],
            "configured_model_available": False,
            "error": str(exc),
        }


async def call_ollama(prompt, system_role="You are a helpful and knowledgeable clinical assistant."):
    async with httpx.AsyncClient(timeout=180.0) as client:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_role},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        try:
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            if resp.status_code == 200:
                return resp.json().get("message", {}).get("content", "").strip()
            return f"Ollama Error: {resp.status_code} - {resp.text}"
        except Exception as exc:
            return f"Ollama Connection Error: {str(exc)}"


async def call_engine(prompt, system_role="You are a helpful and knowledgeable clinical assistant."):
    """
    Unified entry point to call either Gemini or Ollama based on settings/availability.
    """
    if gemini_service.is_available():
        logger.info("Using Gemini Engine...")
        return await gemini_service.generate_content(prompt, system_role=system_role)
    else:
        logger.info("Using Ollama Engine...")
        return await call_ollama(prompt, system_role=system_role)


def _fallback_medical_check(input_data):
    haystack = " ".join(
        [
            input_data.get("symptoms", ""),
            input_data.get("medical_history", ""),
            input_data.get("lifestyle", ""),
        ]
    ).lower()
    return any(keyword in haystack for keyword in MEDICAL_KEYWORDS)


async def is_medical_query(input_data):
    if _fallback_medical_check(input_data):
        return True

    classifier_prompt = (
        "Classify this user request.\n\n"
        f"Symptoms: {input_data.get('symptoms', '')}\n"
        f"Medical History: {input_data.get('medical_history', '')}\n"
        f"Lifestyle: {input_data.get('lifestyle', '')}\n"
        f"Severity: {input_data.get('severity', '')}\n"
        f"Duration: {input_data.get('duration', '')}\n"
        "Respond with only MEDICAL or NON_MEDICAL."
    )
    decision = await call_engine(
        classifier_prompt,
        system_role=MEDICAL_CLASSIFIER_SYSTEM_ROLE,
    )
    return decision.strip().upper().startswith("MEDICAL")


def build_case_brief(input_data):
    conversation_context = input_data.get("conversation_context", "").strip()
    session_summary = input_data.get("session_summary", "").strip()
    requested_follow_up = input_data.get("requested_follow_up", "").strip()
    brief = (
        f"Symptoms: {input_data.get('symptoms', '')}\n"
        f"Pain/Severity: {input_data.get('severity', 5)}/10\n"
        f"Duration: {input_data.get('duration', 'Unknown')}\n"
        f"Medical History: {input_data.get('medical_history', '')}\n"
        f"Lifestyle: {input_data.get('lifestyle', '')}\n"
        f"Preferred detail level: {input_data.get('detail_level', 'Concise')}"
    )
    if session_summary:
        brief += f"\nSession Summary: {session_summary}"
    if conversation_context:
        brief += f"\nPrior Context: {conversation_context}"
    if requested_follow_up:
        brief += f"\nRequested Follow-up: {requested_follow_up}"
    return brief


def build_hybrid_model_context(hybrid_output):
    predicted_conditions = ", ".join(hybrid_output.get("predicted_conditions", [])) or "None"
    return (
        "Hybrid Medical Model Output:\n"
        f"- Architecture: {hybrid_output.get('architecture')}\n"
        f"- BERT model: {hybrid_output.get('bert_model')}\n"
        f"- Clinical RoBERTa model: {hybrid_output.get('clinical_roberta_model')}\n"
        f"- Primary prediction: {hybrid_output.get('primary_prediction')}\n"
        f"- Predicted conditions: {predicted_conditions}\n"
        f"- Urgency level: {hybrid_output.get('urgency_level')}\n"
        f"- Risk score: {hybrid_output.get('risk_score')}\n"
        f"- Confidence: {hybrid_output.get('confidence')}\n"
        f"- Clinical summary: {hybrid_output.get('clinical_summary')}\n"
        f"- Recommended pathway: {hybrid_output.get('recommended_pathway')}"
    )


def normalize_detail_level(detail_level):
    value = str(detail_level or "standard").strip().lower()
    aliases = {
        "concise": "quick",
        "quick": "quick",
        "standard": "standard",
        "detailed": "detailed",
        "detail": "detailed",
    }
    return aliases.get(value, "standard")


def get_detail_instruction(detail_level):
    mode = normalize_detail_level(detail_level)
    if mode == "detailed":
        return (
            "Return a detailed but readable response with these sections: "
            "Assessment Summary, Likely Concerns, Next Steps, Red Flags, Disclaimer. "
            "Use short paragraphs or bullets where helpful."
        )
    if mode == "quick":
        return (
            "Return a very short response only. Keep it to 2 or 3 sentences total, no bullets. "
            "Mention the leading concern, one most important next step, one urgent red flag, "
            "and a very short disclaimer."
        )
    return (
        "Return a standard response. Keep it focused and readable in 4 to 6 sentences, no long lists. "
        "Mention the likely concern, immediate next step, one or two red flags, and a short disclaimer."
    )


def build_input_quality(input_data):
    notes = []
    score = 100
    if len(input_data.get("symptoms", "").strip()) < 8:
        score -= 25
        notes.append("Add a little more symptom detail for a stronger assessment.")
    if not input_data.get("duration", "").strip():
        score -= 15
        notes.append("Including duration improves the medical review.")
    if not input_data.get("medical_history", "").strip():
        score -= 15
        notes.append("Relevant medical history can improve accuracy.")
    if int(input_data.get("severity", 5)) <= 0:
        score -= 10
        notes.append("A severity estimate helps with urgency triage.")
    if not notes:
        notes.append("Input quality is good for a reliable first-pass assessment.")
    return {
        "score": max(0, score),
        "notes": notes,
    }


def detect_red_flags(input_data, hybrid_output):
    text = " ".join(
        [
            input_data.get("symptoms", ""),
            input_data.get("medical_history", ""),
            input_data.get("lifestyle", ""),
        ]
    ).lower()
    hits = [term for term in RED_FLAG_TERMS if term in text]
    if hybrid_output.get("urgency_level") == "High" and not hits:
        hits.append("high-risk symptom pattern")
    return hits


def build_suggested_follow_ups(hybrid_output, red_flags):
    items = [
        "What symptoms should I monitor next?",
        "When should I see a doctor or go to urgent care?",
        "What red flags mean I should get emergency help?",
    ]
    if hybrid_output.get("primary_prediction"):
        items.insert(0, f"What does {hybrid_output['primary_prediction']} usually mean?")
    if red_flags:
        items.insert(1, "Can you explain the warning signs in simpler language?")
    deduped = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped[:4]


def build_session_summary(final_response, hybrid_output):
    return (
        f"Leading concern: {hybrid_output.get('primary_prediction', 'General evaluation')}. "
        f"Urgency: {hybrid_output.get('urgency_level', 'Unknown')}. "
        f"Last response summary: {final_response[:220]}"
    )


async def validate_final_response(case_brief, hybrid_context, agent_outputs, final_assessment, detail_level):
    agent_summary = "\n\n".join(
        f"{agent['title']}:\n{agent['content']}" for agent in agent_outputs
    ) or "No agent outputs available."
    mode = normalize_detail_level(detail_level)
    mode_extra = {
        "quick": "If the draft is too long, shorten it aggressively.",
        "standard": "Keep the answer moderate in length and easy to scan.",
        "detailed": "Keep the answer comprehensive but still readable.",
    }[mode]
    validation_prompt = (
        "You are the final medical response validator for a clinical assistant.\n"
        "Rewrite the draft only if needed so that it is internally consistent, medically on-topic, "
        "aligned with the requested detail level, and safe.\n"
        "Do not mention internal pipelines, agents, hybrid models, validation, or hidden reasoning.\n"
        "Do not add off-topic content.\n"
        f"{mode_extra}\n"
        f"{get_detail_instruction(detail_level)}\n\n"
        f"Patient case:\n{case_brief}\n\n"
        f"Structured medical context:\n{hybrid_context}\n\n"
        f"Agent outputs:\n{agent_summary}\n\n"
        f"Draft final answer:\n{final_assessment}\n\n"
        "Return only the final patient-facing answer."
    )
    return await call_engine(
        validation_prompt,
        system_role="You are a cautious clinical reviewer ensuring the final patient-facing answer is clear, safe, and correctly formatted.",
    )


class HealthAssessmentFramework:
    async def run_framework(self, input_data):
        logger.info("Processing assessment request with multi-agent clinical workflow...")
        
        # Check engine availability
        using_gemini = gemini_service.is_available()
        active_model = gemini_service.get_active_model_name() if using_gemini else settings.OLLAMA_MODEL
        
        if not using_gemini:
            ollama_status = await get_ollama_status()
            if not ollama_status["reachable"]:
                raise RuntimeError(
                    f"Ollama is not reachable at {OLLAMA_BASE_URL}. "
                    "Start Ollama or enable Gemini API before requesting an assessment."
                )
            if not ollama_status["configured_model_available"]:
                available = ", ".join(ollama_status["available_models"]) or "none"
                raise RuntimeError(
                    f"Configured Ollama model '{OLLAMA_MODEL}' is not available. "
                    f"Available models: {available}. Pull the model or change OLLAMA_MODEL."
                )

        if not await is_medical_query(input_data):
            return {
                "assessment": "",
                "final_response": "",
                "blocked": True,
                "reason": "medical_only",
                "message": "This assistant only handles medical and health-related questions.",
                "hybrid_model": None,
                "agents": [],
                "workflow": {
                    "mode": "medical-domain-guard",
                    "pipeline": ["input", "medical_guardrail"],
                    "stages": [
                        {"label": "Input received", "status": "completed"},
                        {"label": "Medical-domain validation", "status": "blocked"},
                    ],
                    "agent_count": 0,
                    "engine": "Gemini API" if using_gemini else "Local Ollama",
                    "model": active_model,
                },
            }

        detail_level = normalize_detail_level(input_data.get("detail_level", "standard"))
        input_data["detail_level"] = detail_level.title()
        case_brief = build_case_brief(input_data)
        hybrid_output = hybrid_medical_model.analyze(input_data)
        hybrid_context = build_hybrid_model_context(hybrid_output)
        agent_outputs = []
        shared_context = [f"Hybrid Medical Model Stage:\n{hybrid_context}"]
        input_quality = build_input_quality(input_data)
        red_flags = detect_red_flags(input_data, hybrid_output)

        for agent in AGENT_DEFINITIONS:
            prior_findings = "\n\n".join(shared_context) if shared_context else "No prior agent findings yet."
            prompt = (
                "You are part of a hybrid medical pipeline.\n"
                "The request has already been processed by a hybrid BERT + Clinical RoBERTa medical model.\n"
                "Use the hybrid model output as structured evidence before writing your agent response.\n\n"
                "Do not answer non-medical topics. If the case is non-medical, reply exactly with: MEDICAL_ONLY_ASSISTANT.\n\n"
                f"Patient case:\n{case_brief}\n\n"
                f"{hybrid_context}\n\n"
                f"Prior reasoning context:\n{prior_findings}\n\n"
                f"Instruction:\n{agent['instruction']}\n\n"
                f"{get_detail_instruction(detail_level)}"
            )
            output = await call_engine(prompt, system_role=agent["system_role"])
            agent_outputs.append(
                {
                    "id": agent["id"],
                    "title": agent["title"],
                    "icon": agent["icon"],
                    "content": output,
                }
            )
            shared_context.append(f"{agent['title']}:\n{output}")

        final_assessment = agent_outputs[-1]["content"] if agent_outputs else "No assessment returned."
        validated_response = await validate_final_response(
            case_brief,
            hybrid_context,
            agent_outputs,
            final_assessment,
            detail_level,
        )
        if using_gemini:
            active_model = gemini_service.get_active_model_name()
        suggested_follow_ups = build_suggested_follow_ups(hybrid_output, red_flags)
        session_summary = build_session_summary(validated_response, hybrid_output)
        return {
            "assessment": validated_response,
            "final_response": validated_response,
            "hybrid_model": hybrid_output,
            "agents": agent_outputs,
            "ui": {
                "urgency": hybrid_output.get("urgency_level", "Unknown"),
                "red_flags": red_flags,
                "suggested_follow_ups": suggested_follow_ups,
                "input_quality": input_quality,
                "session_summary": session_summary,
                "detail_level": detail_level,
                "symptom_chips": [
                    keyword for keyword in SYMPTOM_CHIP_KEYWORDS
                    if keyword in input_data.get("symptoms", "").lower()
                ],
            },
            "workflow": {
                "mode": "hybrid-model-plus-multi-agent-demo",
                "pipeline": [
                    "input",
                    "hybrid_medical_model",
                    "multi_agent_reasoning",
                    "llm_synthesis",
                    "response_validation",
                ],
                "stages": [
                    {"label": "Input received", "status": "completed"},
                    {"label": "Input quality checked", "status": "completed"},
                    {"label": "Hybrid model analysis completed", "status": "completed"},
                    {"label": f"{len(agent_outputs)} clinical agents reviewed the case", "status": "completed"},
                    {"label": "One combined response generated", "status": "completed"},
                    {"label": f"{detail_level.title()} response validated", "status": "completed"},
                ],
                "agent_count": len(agent_outputs),
                "engine": "Gemini API" if using_gemini else "Local Ollama",
                "model": active_model,
            },
        }


framework = HealthAssessmentFramework()
