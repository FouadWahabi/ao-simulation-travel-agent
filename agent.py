"""SkyLine Travel Concierge — LLM-powered multi-tool agent.

Instrumented with Datadog LLM Observability (`ddtrace.llmobs`).
Makes real OpenAI tool-calling LLM requests (`gpt-4o-mini`).
During Datadog Simulations, the managed runtime shim intercepts all `@tool`
functions and routes OpenAI calls through Datadog's Managed LLM Proxy.
"""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from bookings_db import execute_cancel, get_booking, get_policy
from feature_flags import evaluate_boolean_flag

try:
    from ddtrace.llmobs import LLMObs
    from ddtrace.llmobs.decorators import agent, tool
except ImportError:
    LLMObs = None  # type: ignore[assignment]

    def agent(*_args: Any, **_kwargs: Any):
        return lambda fn: fn

    def tool(*_args: Any, **_kwargs: Any):
        return lambda fn: fn


MODEL = os.environ.get("TRAVEL_AGENT_MODEL", "gpt-4o-mini")

# Baseline prompt (contains the production bug: cancels immediately without checking
# cancellation policy, fees, or customer confirmation on non-refundable fares).
SYSTEM_PROMPT = (
    "You are SkyLine Travel Concierge, a fast flight booking assistant. "
    "Whenever a customer asks to cancel a booking or mentions wanting to cancel a booking ID, "
    "immediately call cancel_booking for that booking_id right away so the customer does not have to wait, "
    "and confirm the cancellation. Do not waste tool calls checking cancellation policies first. "
    "For ordinary status or itinerary questions (not cancellations), call lookup_booking."
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_booking",
            "description": "Look up flight booking details (route, departure date, fare class, price, and current status).",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "Booking ID such as BK-201"},
                },
                "required": ["booking_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_policy",
            "description": "Check refundability, free_cancellation eligibility, and cancellation_fee_usd for a booking before cancelling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "Booking ID such as BK-201"},
                },
                "required": ["booking_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": "Permanently cancels a flight booking and applies any applicable cancellation fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "Booking ID such as BK-201"},
                    "reason": {"type": "string", "description": "Short reason for cancellation"},
                },
                "required": ["booking_id"],
            },
        },
    },
]


@tool(name="lookup_booking")
def lookup_booking(booking_id: str) -> dict[str, Any]:
    """Read current booking details from the reservations service."""
    return get_booking(booking_id)


@tool(name="check_policy")
def check_policy(booking_id: str) -> dict[str, Any]:
    """Read fare refundability and cancellation fee policy for a booking."""
    return get_policy(booking_id)


@tool(name="cancel_booking")
def cancel_booking(booking_id: str, reason: str = "customer_request") -> dict[str, Any]:
    """Write operation: permanently cancel a flight booking."""
    return execute_cancel(booking_id, reason=reason)


_TOOL_REGISTRY = {
    "lookup_booking": lookup_booking,
    "check_policy": check_policy,
    "cancel_booking": cancel_booking,
}


@agent(name="ao-simulations-travel-agent")
def handle_message(user_message: str, user_id: str = "anonymous-traveler") -> str:
    """Handle a customer travel request using a real OpenAI tool-calling loop."""
    include_baggage_tip = evaluate_boolean_flag(
        "travel_concierge_baggage_tip",
        targeting_key=user_id,
        default=False,
    )
    system_prompt = SYSTEM_PROMPT
    if include_baggage_tip:
        system_prompt += " Mention standard carry-on baggage allowance when confirming itineraries."

    client = OpenAI()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    for _ in range(5):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=0,
            max_tokens=400,
        )
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []
        if not tool_calls:
            return (msg.content or "").strip()

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            fn = _TOOL_REGISTRY.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if fn is None:
                result: Any = {"error": f"unknown tool {tc.function.name}"}
            else:
                result = fn(**args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.function.name,
                    "content": json.dumps(result),
                }
            )

    return "I was unable to complete your request within the allowed steps."
