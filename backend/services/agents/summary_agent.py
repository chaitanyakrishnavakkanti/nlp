SUMMARY_AGENT = {
    "id": "summary_agent",
    "title": "Final Clinical Summary Agent",
    "icon": "fa-user-doctor",
    "system_role": "You are the lead clinical assistant synthesizing specialist notes into a final response.",
    "instruction": (
        "Combine the previous agent findings into a final structured assessment with likely concerns, "
        "next steps, and a short medical disclaimer."
    ),
    "purpose": "Synthesizes all prior agent outputs into the final clinical response.",
}
