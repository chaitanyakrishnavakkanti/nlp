
import logging

logger = logging.getLogger("nlpify")

class ClinicalKnowledgeBase:
    """
    Local Clinical Decision Support (CDS) Knowledge Base.
    Provides 'Ground Truth' medical facts for common symptoms to prevent LLM hallucinations.
    """
    def __init__(self):
        # Structured Medical Facts for Common Symptoms
        self.kb = {
            "chest pain": {
                "likely": ["Musculoskeletal strain", "Acid reflux (GERD)", "Anxiety"],
                "serious": ["Myocardial infarction (Heart Attack)", "Pulmonary embolism"],
                "actions": ["Check vitals", "Perform EKG", "Inquire about pain radiation"],
                "contraindications": ["Avoid heavy exertion until cardiac cause ruled out"]
            },
            "cough": {
                "likely": ["Viral URI (Common Cold)", "Post-nasal drip", "Bronchitis"],
                "serious": ["Pneumonia", "Heart failure (if associated with edema)"],
                "actions": ["Auscultate lungs", "Check oxygen saturation"],
                "contraindications": ["Avoid antibiotics for viral origins"]
            },
            "cold": {
                "likely": ["Rhinovirus", "Influenza", "Seasonal allergies"],
                "serious": ["Secondary bacterial infection"],
                "actions": ["Symptomatic relief", "Hydration", "Rest"],
                "contraindications": ["No role for steroids in simple viral URIs"]
            },
            "headache": {
                "likely": ["Tension headache", "Migraine", "Dehydration"],
                "serious": ["Meningitis", "Subarachnoid hemorrhage"],
                "actions": ["Neurological exam", "Blood pressure check"],
                "contraindications": ["Avoid narcotics for primary headache management"]
            }
        }

    def get_clinical_facts(self, symptoms: str) -> str:
        symptoms = symptoms.lower()
        facts = []
        
        for key, data in self.kb.items():
            if key in symptoms:
                fact_block = f"""
                [CLINICAL GROUND TRUTH: {key.upper()}]
                - Likely Causes: {', '.join(data['likely'])}
                - Serious Differentials: {', '.join(data['serious'])}
                - Recommended Actions: {', '.join(data['actions'])}
                - Contraindications: {', '.join(data['contraindications'])}
                """
                facts.append(fact_block)
        
        if not facts:
            return "No specific local clinical guidelines found for these symptoms. Use general medical best practices."
            
        return "\n".join(facts)

clinical_kb = ClinicalKnowledgeBase()
