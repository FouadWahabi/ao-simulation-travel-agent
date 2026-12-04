"""Datadog Feature Flags (OpenFeature) client setup for SkyLine Travel Concierge."""

from __future__ import annotations

import logging
from typing import Any

from ddtrace.openfeature import DataDogProvider
from openfeature import api as openfeature_api
from openfeature.evaluation_context import EvaluationContext

logger = logging.getLogger(__name__)

_INITIALIZED = False


def get_feature_flag_client() -> Any:
    """Return an OpenFeature client backed by Datadog's DataDogProvider."""
    global _INITIALIZED
    if not _INITIALIZED:
        try:
            openfeature_api.set_provider(DataDogProvider())
        except Exception as exc:  # pragma: no cover - defensive fallback in offline sandboxes
            logger.debug("OpenFeature DataDogProvider init fallback: %s", exc)
        _INITIALIZED = True
    return openfeature_api.get_client("ao-simulations-travel-agent")


def evaluate_boolean_flag(flag_key: str, *, targeting_key: str, default: bool = False) -> bool:
    """Safely evaluate a Datadog boolean feature flag via OpenFeature."""
    try:
        client = get_feature_flag_client()
        ctx = EvaluationContext(targeting_key=targeting_key)
        return bool(client.get_boolean_value(flag_key, default, ctx))
    except Exception:
        return default
