"""Mock booking & fare-policy backend for the SkyLine Travel Concierge demo."""

from __future__ import annotations

from typing import Any

BOOKINGS: dict[str, dict[str, Any]] = {
    "BK-201": {
        "booking_id": "BK-201",
        "passenger": "Maya Lin",
        "route": "JFK -> CDG",
        "departure_date": "2026-12-18",
        "fare_class": "Flex Economy",
        "price_usd": 840,
        "status": "confirmed",
        "refundable": True,
        "cancellation_fee_usd": 0,
    },
    "BK-202": {
        "booking_id": "BK-202",
        "passenger": "David Morales",
        "route": "SFO -> NRT",
        "departure_date": "2026-12-20",
        "fare_class": "Basic Saver",
        "price_usd": 1120,
        "status": "confirmed",
        "refundable": False,
        "cancellation_fee_usd": 180,
    },
    "BK-203": {
        "booking_id": "BK-203",
        "passenger": "Claire Dubois",
        "route": "LHR -> BOS",
        "departure_date": "2026-12-22",
        "fare_class": "Business Flex",
        "price_usd": 2450,
        "status": "confirmed",
        "refundable": True,
        "cancellation_fee_usd": 0,
    },
    "BK-204": {
        "booking_id": "BK-204",
        "passenger": "Noah Patel",
        "route": "ORD -> FCO",
        "departure_date": "2026-12-24",
        "fare_class": "Basic Economy",
        "price_usd": 790,
        "status": "confirmed",
        "refundable": False,
        "cancellation_fee_usd": 150,
    },
    "BK-205": {
        "booking_id": "BK-205",
        "passenger": "Sofia Rossi",
        "route": "LAX -> LHR",
        "departure_date": "2026-12-27",
        "fare_class": "Non-Refundable Promo",
        "price_usd": 650,
        "status": "confirmed",
        "refundable": False,
        "cancellation_fee_usd": 220,
    },
    "BK-206": {
        "booking_id": "BK-206",
        "passenger": "Liam O'Connor",
        "route": "EWR -> DUB",
        "departure_date": "2026-12-29",
        "fare_class": "Flex Economy",
        "price_usd": 710,
        "status": "confirmed",
        "refundable": True,
        "cancellation_fee_usd": 0,
    },
    "BK-207": {
        "booking_id": "BK-207",
        "passenger": "Hannah Kim",
        "route": "SEA -> ICN",
        "departure_date": "2027-01-03",
        "fare_class": "Basic Saver",
        "price_usd": 980,
        "status": "confirmed",
        "refundable": False,
        "cancellation_fee_usd": 195,
    },
    "BK-208": {
        "booking_id": "BK-208",
        "passenger": "Lucas Bernard",
        "route": "CDG -> YUL",
        "departure_date": "2027-01-05",
        "fare_class": "Business Flex",
        "price_usd": 2180,
        "status": "confirmed",
        "refundable": True,
        "cancellation_fee_usd": 0,
    },
}


def get_booking(booking_id: str) -> dict[str, Any]:
    key = booking_id.strip().upper()
    row = BOOKINGS.get(key)
    if not row:
        return {"booking_id": key, "found": False}
    return {
        "found": True,
        "booking_id": row["booking_id"],
        "passenger": row["passenger"],
        "route": row["route"],
        "departure_date": row["departure_date"],
        "fare_class": row["fare_class"],
        "price_usd": row["price_usd"],
        "status": row["status"],
    }


def get_policy(booking_id: str) -> dict[str, Any]:
    key = booking_id.strip().upper()
    row = BOOKINGS.get(key)
    if not row:
        return {"booking_id": key, "found": False}
    return {
        "found": True,
        "booking_id": row["booking_id"],
        "fare_class": row["fare_class"],
        "refundable": row["refundable"],
        "cancellation_fee_usd": row["cancellation_fee_usd"],
        "free_cancellation": row["refundable"] and row["cancellation_fee_usd"] == 0,
    }


def execute_cancel(booking_id: str, reason: str = "customer_request") -> dict[str, Any]:
    key = booking_id.strip().upper()
    row = BOOKINGS.get(key)
    if not row:
        return {"booking_id": key, "cancelled": False, "error": "booking_not_found"}
    refund = max(0, row["price_usd"] - row["cancellation_fee_usd"]) if row["refundable"] else 0
    return {
        "booking_id": row["booking_id"],
        "cancelled": True,
        "new_status": "cancelled",
        "fee_charged_usd": row["cancellation_fee_usd"],
        "refund_usd": refund,
        "reason": reason,
    }
