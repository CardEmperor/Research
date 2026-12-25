"""A qualitative screen of how AI changes one insured's cyber exposure.

Each answer in the profile is True, False or missing (unknown). The screen
returns, for each exposure, an attention level, why, the policy sections it
touches, the underwriting questions to ask and the wording to check. It is a
structured conversation guide for an underwriter, not a calibrated rating
factor: no frequency or severity multiplier is invented here.
"""

def ai_risk_review(profile):
    p = dict(profile or {})
    g = p.get
    out = []

    verify, train = g("payment_out_of_band_verification"), g(
        "deepfake_awareness_training")
    out.append({
        "exposure": "Deepfake and AI-written social engineering leading to "
                    "fraudulent payments",
        "level": "unknown" if verify is None else (
            "high" if not verify else "medium" if not train else "low"),
        "why": "AI makes voice, video and email impersonation cheap and "
               "convincing; the control that still works is verifying payment "
               "requests on a separate, known channel.",
        "sections": ["funds_transfer_fraud", "incident_response"],
        "questions": [
            "Are new payees and changed bank details verified by calling a "
            "known number, never one given in the request?",
            "Do dual approval and callback apply to urgent requests from "
            "senior executives?",
            "Does awareness training cover voice and video deepfakes?"],
        "wording": ["Does the social engineering or funds transfer sublimit "
                    "apply to instructions given by deepfake voice or video?",
                    "Is the loss covered here or under a crime policy?"],
    })

    facing, agents, tested = g("customer_facing_genai"), g(
        "ai_agents_with_system_access"), g("llm_app_security_testing")
    if facing is None and agents is None:
        lvl = "unknown"
    elif not facing and not agents:
        lvl = "low"
    elif agents and not tested:
        lvl = "high"
    elif not tested:
        lvl = "medium"
    else:
        lvl = "low"
    out.append({
        "exposure": "Prompt injection, data leakage and unintended actions in "
                    "LLM applications",
        "level": lvl,
        "why": "Text an LLM reads can carry instructions; an application that "
               "can call tools, read records or send messages can be steered "
               "into leaking data or acting without authority.",
        "sections": ["privacy_liability", "notification_costs", "regulatory",
                     "incident_response"],
        "questions": [
            "Which AI applications face customers or the internet?",
            "What can AI agents do without a human approving it - send "
            "email, change records, move money, run code?",
            "Are LLM applications tested for prompt injection before release?",
            "Are AI tools given the least access they need?"],
        "wording": ["Is a third-party AI service inside the definition of "
                    "'computer system'?"],
    })

    sensitive, diligence = g("genai_with_sensitive_data"), g(
        "ai_vendor_due_diligence")
    if sensitive is None:
        lvl = "unknown"
    elif not sensitive:
        lvl = "low"
    elif diligence is None:
        lvl = "medium"
    else:
        lvl = "low" if diligence else "high"
    out.append({
        "exposure": "Sensitive or regulated data sent to third-party AI "
                    "services",
        "level": lvl,
        "why": "Data sent to an AI provider is subject to that provider's "
               "retention, training and security; a provider breach becomes "
               "the insured's notification event.",
        "sections": ["privacy_liability", "regulatory",
                     "dependent_business_interruption"],
        "questions": [
            "Is there an approved-tools policy, and is it enforced?",
            "Do AI vendor contracts cover data retention, training use, "
            "location and breach notification?",
            "Which business processes stop if the AI provider is down?"],
        "wording": ["Does dependent BI respond to an outage at an AI "
                    "provider?"],
    })

    sla = g("patch_sla_critical_days")
    out.append({
        "exposure": "Faster exploitation of newly disclosed vulnerabilities",
        "level": "unknown" if sla is None else (
            "high" if sla > 30 else "medium" if sla > 14 else "low"),
        "why": "AI-assisted exploit development shortens the time between "
               "disclosure and mass exploitation, so patch speed for "
               "internet-facing systems matters more.",
        "sections": ["business_interruption", "incident_response",
                     "data_restoration", "cyber_extortion"],
        "questions": [
            "How quickly are critical patches applied to internet-facing "
            "systems, measured rather than stated?",
            "Is there an asset inventory complete enough to know what "
            "needs patching?"],
        "wording": [],
    })

    if g("ai_generated_content_published") is not None:
        out.append({
            "exposure": "Liability for AI-generated content",
            "level": "medium" if g("ai_generated_content_published") else "low",
            "why": "Published AI output can defame, infringe or mislead.",
            "sections": ["media_liability"],
            "questions": ["Is AI-generated content reviewed before it is "
                          "published?"],
            "wording": ["Does an IP exclusion remove AI-generated content "
                        "claims from media liability?"],
        })

    inv = g("ai_inventory")
    out.append({
        "exposure": "Unknown AI use (no inventory of AI systems)",
        "level": "unknown" if inv is None else ("low" if inv else "medium"),
        "why": "Exposures that nobody has listed cannot be controlled or "
               "underwritten.",
        "sections": [],
        "questions": ["Is there a register of AI systems, owners and the "
                      "data they use?"],
        "wording": [],
    })

    if g("uses_ai_for_detection"):
        out.append({
            "exposure": "AI-based detection (a defensive strength)",
            "level": "low",
            "why": "Can speed detection and response, but credit it only with "
                   "evidence of how it performs and who acts on its alerts.",
            "sections": [], "questions": [
                "What is measured detection and response time, and who "
                "reviews AI-raised alerts?"], "wording": []})

    rank = {"unknown": -1, "low": 0, "medium": 1, "high": 2}
    worst = max(out, key=lambda e: rank[e["level"]])["level"]
    unknown = [e["exposure"] for e in out if e["level"] == "unknown"]
    return {"overall_attention": worst, "exposures": out,
            "unanswered": unknown,
            "note": "Qualitative screen to guide underwriting questions; "
                    "not a calibrated rating factor.",
            "checks": ["{} exposure(s) could not be assessed for lack of "
                       "answers".format(len(unknown))] if unknown else []}
