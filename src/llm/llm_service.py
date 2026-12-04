"""
OpenAI API Integration Service for Stage 3 Risk Explanations.

Project: LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

Requirements:
1. Read API credentials strictly from environment variables (optional local .env).
2. Never hardcode API keys or expose them in logs, exceptions, or API responses.
3. Configurable model name, timeout, and max_tokens.
4. Graceful handling of missing SDK, missing key, timeouts, rate limits, API errors,
   and malformed JSON responses.
5. Deterministic structured fallback when the OpenAI API is unavailable.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from src.llm.prompts import (
    PROMPT_VERSION,
    REQUIRED_LLM_SECTIONS,
    build_risk_explanation_messages,
)

logger = logging.getLogger(__name__)


def _load_dotenv_if_present(env_path: Optional[Path] = None) -> None:
    """Lightweight .env reader that sets unset env vars without requiring python-dotenv."""
    path = env_path or (Path(__file__).resolve().parent.parent.parent / ".env")
    if not path.is_file():
        return
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


class LLMService:
    """
    Wrapper around the official OpenAI Python SDK with strict output validation
    and deterministic fallback when the external LLM service is unavailable.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_tokens: Optional[int] = None,
        client: Optional[Any] = None,
    ):
        _load_dotenv_if_present()
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "").strip()
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else os.environ.get("OPENAI_TIMEOUT_SECONDS", "20")
        )
        self.max_tokens = int(
            max_tokens if max_tokens is not None else os.environ.get("OPENAI_MAX_TOKENS", "900")
        )
        self._injected_client = client

    def is_configured(self) -> bool:
        """Return True if an injected client or non-placeholder API key is available."""
        if self._injected_client is not None:
            return True
        if not self.api_key or self.api_key == "your-openai-api-key-here":
            return False
        return True

    def generate_explanation(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate a validated 6-section explanation using the OpenAI API,
        falling back gracefully to a deterministic structured summary on error.
        """
        messages = build_risk_explanation_messages(context)

        if not self.is_configured():
            return self._build_fallback(
                context,
                reason="OPENAI_API_KEY is not configured; using deterministic fallback explanation.",
            )

        try:
            client = self._get_client()
        except ImportError:
            return self._build_fallback(
                context,
                reason="Official openai Python SDK is not installed; using deterministic fallback explanation.",
            )
        except Exception as exc:
            logger.warning("Failed to initialize OpenAI client: %s", type(exc).__name__)
            return self._build_fallback(
                context,
                reason=f"LLM client initialization failed ({type(exc).__name__}); using deterministic fallback.",
            )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
                response_format={"type": "json_object"},
            )
            raw_content = response.choices[0].message.content
            parsed = self._validate_llm_json(raw_content)
            return {
                "llm_available": True,
                "llm_status": "ok",
                "model": self.model,
                "prompt_version": PROMPT_VERSION,
                "sections": parsed,
                "fallback_reason": None,
            }
        except Exception as exc:
            err_name = type(exc).__name__
            logger.warning("OpenAI API request failed (%s); falling back to deterministic explanation.", err_name)
            return self._build_fallback(
                context,
                reason=f"LLM service unavailable ({err_name}); using deterministic fallback explanation.",
            )

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        from openai import OpenAI
        return OpenAI(api_key=self.api_key, timeout=self.timeout_seconds)

    def _validate_llm_json(self, raw_content: Optional[str]) -> Dict[str, str]:
        """
        Validate that the LLM output is valid JSON containing exact required keys,
        string values only, and within strict per-section and total size limits.
        """
        MAX_SECTION_CHARS = 2000
        MAX_TOTAL_CHARS = 10000

        if not raw_content or not isinstance(raw_content, str):
            raise ValueError("Empty or non-string LLM response")

        if len(raw_content) > MAX_TOTAL_CHARS * 2:
            raise ValueError("Raw LLM response exceeds maximum allowed size")

        data = json.loads(raw_content)
        if not isinstance(data, dict):
            raise ValueError("LLM response JSON must be an object")

        expected_keys = set(REQUIRED_LLM_SECTIONS)
        actual_keys = set(data.keys())
        if actual_keys != expected_keys:
            raise ValueError(
                f"LLM response keys mismatch: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
            )

        validated: Dict[str, str] = {}
        total_chars = 0
        for key in REQUIRED_LLM_SECTIONS:
            val = data[key]
            if not isinstance(val, str):
                raise ValueError(f"LLM section '{key}' must be a string, got {type(val).__name__}")
            text = val.strip()
            if not text:
                raise ValueError(f"Empty required LLM section '{key}'")
            if len(text) > MAX_SECTION_CHARS:
                raise ValueError(f"LLM section '{key}' exceeds max length ({MAX_SECTION_CHARS} chars)")
            total_chars += len(text)
            validated[key] = text

        if total_chars > MAX_TOTAL_CHARS:
            raise ValueError(f"Total LLM explanation exceeds max length ({MAX_TOTAL_CHARS} chars)")

        return validated

    def _build_fallback(self, context: Dict[str, Any], reason: str) -> Dict[str, Any]:
        """Deterministic structured 6-section explanation used when OpenAI API is unavailable."""
        ml = context.get("ml_prediction", {})
        rules = context.get("rule_engine_assessment", {})

        label = ml.get("predicted_label", "UNKNOWN")
        prob = ml.get("calibrated_failure_probability", 0.0)
        thresh = ml.get("validation_decision_threshold", 0.5)
        model_name = ml.get("selected_model_name", "Selected Model")
        risk_cat = rules.get("predicted_risk_category", "UNKNOWN")

        contribs = ml.get("top_model_contributions", [])
        if contribs:
            factor_str = "; ".join(
                f"{c['feature']}={c['value']} ({c['direction']}, {c['model_contribution']})"
                for c in contribs[:5]
            )
        else:
            global_imp = ml.get("global_feature_importance", [])
            factor_str = (
                "; ".join(f"{g['feature']} (importance={g['global_importance']})" for g in global_imp[:5])
                if global_imp
                else "No model-specific feature contributions available."
            )

        trig = rules.get("triggered_rules", [])
        rule_str = "; ".join(
            f"[{r['rule_type']}] {r['rule_id']}: {r['condition']}"
            for r in trig
        ) or "No rules triggered."

        missing = rules.get("missing_measurements", [])
        invalid = rules.get("invalid_measurements", [])
        unc = rules.get("uncertainty_information", {})

        recs = [
            "Obtain qualified geotechnical engineering review before any field blasting decisions."
        ]
        if missing:
            recs.append(f"Collect missing measurements: {', '.join(missing)}.")
        if invalid:
            recs.append("Verify and correct out-of-range input measurements.")

        sections = {
            "prediction_summary": (
                f"{model_name} classified this event as {label} ({risk_cat}) with calibrated "
                f"failure probability {prob:.4f} against validation threshold {thresh:.4f}."
            ),
            "risk_interpretation": (
                f"A calibrated probability of {prob:.4f} is a statistical risk score relative to the "
                f"F-beta (beta=2.0) threshold ({thresh:.4f}), not a guarantee of slope failure or safety."
            ),
            "important_factors": (
                f"Top model factors (statistical associations, not causal proof): {factor_str}"
            ),
            "rule_based_warnings": rule_str,
            "recommendations": " ".join(recs),
            "limitations": (
                f"Uncertainty level: {unc.get('uncertainty_level', 'MODERATE')}. "
                "Model trained on synthetic data (src/utils.py); this research prototype does not "
                "provide certified geotechnical safety assessments."
            ),
        }

        return {
            "llm_available": False,
            "llm_status": "fallback",
            "model": self.model,
            "prompt_version": PROMPT_VERSION,
            "sections": sections,
            "fallback_reason": reason,
        }
