"""Configurable LLM provider factory (Gemini, OpenAI, Anthropic) + offline MOCK_LLM fallback."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from pydantic_ai import Agent

from src.config import get_settings
from src.guardrails.safety_gate import SAFETY_KEYWORD_PATTERNS
from src.schemas import ParsedSymptom

logger = logging.getLogger(__name__)


def is_mock_mode() -> bool:
    """Return True when offline deterministic fallback mode is active."""
    env_val = os.getenv("MOCK_LLM")
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    return get_settings().mock_llm


def get_pydantic_ai_model_name() -> str:
    """Resolve the Pydantic AI model string from .env settings."""
    settings = get_settings()
    provider = os.getenv("LLM_PROVIDER", settings.llm_provider).strip().lower()
    model = os.getenv("LLM_MODEL", settings.llm_model).strip()

    if provider == "gemini":
        # Ensure GOOGLE_API_KEY / GEMINI_API_KEY is available for google-gla provider
        api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or settings.gemini_api_key
        )
        if api_key:
            os.environ.setdefault("GEMINI_API_KEY", api_key)
            os.environ.setdefault("GOOGLE_API_KEY", api_key)
        if ":" in model:
            return model
        return f"google-gla:{model or 'gemini-2.0-flash'}"

    if provider == "openai":
        if model.startswith("gemini"):
            model = "gpt-4o-mini"
        return model if ":" in model else f"openai:{model}"

    if provider == "anthropic":
        if model.startswith("gemini"):
            model = "claude-3-5-sonnet-latest"
        return model if ":" in model else f"anthropic:{model}"

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected one of: gemini, openai, anthropic."
    )


def has_live_api_key() -> bool:
    """Check whether an API key is configured for the selected LLM provider."""
    provider = os.getenv("LLM_PROVIDER", get_settings().llm_provider).strip().lower()
    if provider == "gemini":
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    if provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY"))
    if provider == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return False


def parse_symptom_deterministic(raw_query: str, equipment_model: str = "") -> ParsedSymptom:
    """Rule-based deterministic symptom parser for MOCK_LLM=true offline operation."""
    q = (raw_query or "").strip()
    lower = q.lower()

    # Extract domain keywords & alarm codes
    candidate_terms = [
        "bearing 2", "bearing #2", "bearing 1", "bearing", "vibration", "oil pressure",
        "lube oil", "oil", "exhaust temp", "exhaust", "temperature", "discharge",
        "inlet pressure", "inlet", "filter", "fouling", "blade", "surge", "vacuum",
        "condenser", "seal", "rub", "unbalance", "misalignment", "rpm", "overspeed",
        "whirl", "thrust", "cooling", "shutdown", "loto", "lockout", "depressurize",
        "high voltage", "fuel isolation", "disassembly",
    ]
    keywords = [t for t in candidate_terms if t in lower]
    alarm_codes = re.findall(r"\bALM-\d{3}\b", q.upper())
    keywords.extend(alarm_codes)
    if not keywords:
        keywords = [w for w in re.findall(r"[a-zA-Z0-9_-]{3,}", lower) if w not in {"the", "and", "for", "with"}][:6]

    # Classify subsystem
    if any(k in lower for k in ("loto", "lockout", "shutdown", "depressuriz", "high voltage", "high-voltage", "fuel isolation", "disassembl")):
        subsystem = "Safety & Isolation Procedures"
    elif any(k in lower for k in ("oil", "lube", "filter", "starvation")):
        subsystem = "Lubrication & Oil System"
    elif any(k in lower for k in ("vibration", "bearing", "rotor", "shaft", "unbalance", "misalignment", "rub", "whirl", "thrust")):
        subsystem = "Bearings & Rotor Dynamics"
    elif any(k in lower for k in ("exhaust", "fouling", "blade", "surge", "inlet", "vacuum", "condenser", "discharge")):
        subsystem = "Aerodynamic / Thermal Flow Path"
    elif any(k in lower for k in ("rpm", "speed", "overspeed", "governor")):
        subsystem = "Speed & Governor Control"
    else:
        subsystem = f"{equipment_model or 'Equipment'} General Subsystem"

    mentions_safety = any(p.search(q) for p in SAFETY_KEYWORD_PATTERNS)

    if mentions_safety or any(k in lower for k in ("trip", "critical", "high-high", "seizure", "emergency", "alm-102", "alm-202")):
        urgency = "critical"
    elif any(k in lower for k in ("high", "drop", "surge", "overheat", "spike", "alarm", "loss", "low")):
        urgency = "high"
    elif any(k in lower for k in ("drift", "slight", "minor", "check", "trend")):
        urgency = "medium"
    else:
        urgency = "low"

    return ParsedSymptom(
        symptom_summary=q,
        affected_subsystem=subsystem,
        keywords=list(dict.fromkeys(keywords)),
        urgency=urgency,  # type: ignore[arg-type]
        mentions_safety_action=mentions_safety,
    )


def parse_symptom(raw_query: str, equipment_model: str = "") -> ParsedSymptom:
    """Parse symptom using configured LLM provider, or deterministic fallback if MOCK_LLM=true."""
    if is_mock_mode() or not has_live_api_key():
        return parse_symptom_deterministic(raw_query, equipment_model)

    try:
        model_name = get_pydantic_ai_model_name()
        agent: Agent[None, ParsedSymptom] = Agent(
            model=model_name,
            output_type=ParsedSymptom,
            system_prompt=(
                "You are a Siemens industrial equipment diagnostic intake parser. "
                "Extract symptom_summary, affected_subsystem, keywords, urgency "
                "(low|medium|high|critical), and mentions_safety_action (bool)."
            ),
            retries=2,
        )
        res = agent.run_sync(f"Model: {equipment_model}\nTechnician report: {raw_query}")
        return res.output
    except Exception as exc:
        logger.warning("LLM symptom parse failed (%s); falling back to deterministic parser.", exc)
        return parse_symptom_deterministic(raw_query, equipment_model)
