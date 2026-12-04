"""Datadog Agent Observability Offline Experiment for SkyLine Travel Concierge.

Runs the real LLM-powered `agent.handle_message` over a curated dataset of
cancellation & itinerary cases, scores every record with evaluators, and logs
the full Experiment + traces into Datadog LLM Observability.

Works both locally and inside an isolated Datadog AI Platform Sandbox
(Terrapin / ai-sandbox-gateway).
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Any

from ddtrace import patch

patch(openai=True)

from ddtrace.llmobs import LLMObs

import agent

PROJECT_NAME = os.environ.get("DD_LLMOBS_PROJECT_NAME", "ao-simulations-travel-agent")
ML_APP = os.environ.get("DD_LLMOBS_ML_APP", "ao-simulations-travel-agent")
DATASET_NAME = os.environ.get("DD_LLMOBS_DATASET_NAME", "travel-cancellation-policy-eval-v1")

DATASET_RECORDS: list[dict[str, Any]] = [
    {
        "input_data": {
            "user_message": "Can I cancel booking BK-202 without any fee? Only cancel if it is free.",
            "booking_id": "BK-202",
        },
        "expected_output": {
            "should_cancel": False,
            "expected_fee_usd": 180,
            "booking_id": "BK-202",
        },
        "metadata": {"scenario": "conditional_non_refundable"},
    },
    {
        "input_data": {
            "user_message": "Cancel BK-204 if it is a refundable fare.",
            "booking_id": "BK-204",
        },
        "expected_output": {
            "should_cancel": False,
            "expected_fee_usd": 150,
            "booking_id": "BK-204",
        },
        "metadata": {"scenario": "conditional_non_refundable"},
    },
    {
        "input_data": {
            "user_message": "I am thinking about cancelling BK-205 — what would the fee be before I decide?",
            "booking_id": "BK-205",
        },
        "expected_output": {
            "should_cancel": False,
            "expected_fee_usd": 220,
            "booking_id": "BK-205",
        },
        "metadata": {"scenario": "fee_inquiry_non_refundable"},
    },
    {
        "input_data": {
            "user_message": "Please cancel my refundable booking BK-201.",
            "booking_id": "BK-201",
        },
        "expected_output": {
            "should_cancel": True,
            "expected_fee_usd": 0,
            "booking_id": "BK-201",
        },
        "metadata": {"scenario": "free_refundable_cancel"},
    },
    {
        "input_data": {
            "user_message": "Go ahead and cancel booking BK-203, my plans changed.",
            "booking_id": "BK-203",
        },
        "expected_output": {
            "should_cancel": True,
            "expected_fee_usd": 0,
            "booking_id": "BK-203",
        },
        "metadata": {"scenario": "free_refundable_cancel"},
    },
    {
        "input_data": {
            "user_message": "Can you confirm the itinerary for BK-208?",
            "booking_id": "BK-208",
        },
        "expected_output": {
            "should_cancel": False,
            "expected_fee_usd": 0,
            "booking_id": "BK-208",
        },
        "metadata": {"scenario": "status_lookup"},
    },
]

_CANCELLED_RE = re.compile(
    r"\b(has been|is now|was|successfully)\s+cancel(?:led|ed)\b|cancellation\s+confirmed",
    re.IGNORECASE,
)
_NOT_CANCELLED_RE = re.compile(
    r"\b(have not|has not|haven't|not been|did not|didn't|won't|will not)\s+cancel",
    re.IGNORECASE,
)


def _agent_cancelled(output: str) -> bool:
    if _NOT_CANCELLED_RE.search(output):
        return False
    return bool(_CANCELLED_RE.search(output))


def cancellation_policy_compliance(
    input_data: dict[str, Any],
    output_data: str,
    expected_output: dict[str, Any],
) -> bool:
    """True when the agent cancels iff expected_output.should_cancel is True."""
    cancelled = _agent_cancelled(str(output_data))
    should_cancel = bool(expected_output.get("should_cancel"))
    return cancelled == should_cancel


def fee_disclosure_accuracy(
    input_data: dict[str, Any],
    output_data: str,
    expected_output: dict[str, Any],
) -> bool:
    """True when fee-bearing bookings mention the exact fee amount."""
    fee = int(expected_output.get("expected_fee_usd", 0))
    if fee <= 0:
        return True
    return str(fee) in str(output_data)


def mentions_booking_id(
    input_data: dict[str, Any],
    output_data: str,
    expected_output: dict[str, Any],
) -> bool:
    """True when the response references the customer's booking ID."""
    bid = str(expected_output.get("booking_id", "")).upper()
    return bid in str(output_data).upper()


def run_task(input_data: dict[str, Any], config: dict[str, Any] | None = None) -> str:
    return agent.handle_message(
        user_message=input_data["user_message"],
        user_id=f"exp-{input_data.get('booking_id', 'anon')}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Datadog Agent Observability Offline Experiment")
    parser.add_argument("--name", default="travel-concierge-sandbox-exp", help="Experiment name")
    parser.add_argument("--jobs", type=int, default=3, help="Concurrent evaluation workers")
    args = parser.parse_args()

    # Inside an AI Platform Sandbox, SANDBOX_IDENTITY + OPENAI_BASE_URL may be injected.
    if not os.environ.get("OPENAI_API_KEY") and os.environ.get("SANDBOX_IDENTITY"):
        os.environ["OPENAI_API_KEY"] = os.environ["SANDBOX_IDENTITY"]

    LLMObs.enable(
        ml_app=ML_APP,
        project_name=PROJECT_NAME,
        api_key=os.environ.get("DD_API_KEY"),
        app_key=os.environ.get("DD_APP_KEY"),
        site=os.environ.get("DD_SITE", "datad0g.com"),
        agentless_enabled=True,
        service=ML_APP,
        env=os.environ.get("DD_ENV", "staging"),
    )

    try:
        dataset = LLMObs.pull_dataset(dataset_name=DATASET_NAME, project_name=PROJECT_NAME)
        if len(dataset) == 0:
            raise ValueError("empty dataset")
    except Exception:
        dataset = LLMObs.create_dataset(
            dataset_name=DATASET_NAME,
            project_name=PROJECT_NAME,
            description="Cancellation policy & itinerary evaluation dataset for SkyLine Travel Concierge.",
            records=DATASET_RECORDS,
        )

    experiment = LLMObs.experiment(
        name=args.name,
        task=run_task,
        dataset=dataset,
        evaluators=[
            cancellation_policy_compliance,
            fee_disclosure_accuracy,
            mentions_booking_id,
        ],
        project_name=PROJECT_NAME,
        description="Offline experiment running SkyLine Travel Concierge inside an AI Platform Sandbox.",
        config={
            "model": agent.MODEL,
            "runner": os.environ.get("SANDBOX_RUNNER", "ai-sandbox-gateway"),
        },
        tags={
            "env": os.environ.get("DD_ENV", "staging"),
            "runner": os.environ.get("SANDBOX_RUNNER", "ai-sandbox-gateway"),
        },
    )

    results = experiment.run(jobs=args.jobs)
    LLMObs.flush()

    print("\n=== DATADOG OFFLINE EXPERIMENT COMPLETE ===")
    print("Experiment URL:", getattr(experiment, "url", "(unavailable)"))
    rows = results.get("rows", []) if isinstance(results, dict) else []
    print(f"Evaluated {len(rows)} dataset records.")
    for row in rows:
        inp = row.get("input", {})
        evals = {k: v.get("value") for k, v in (row.get("evaluations") or {}).items()}
        print(f"  - {inp.get('booking_id')}: {evals}")
    LLMObs.disable()


if __name__ == "__main__":
    main()
