"""Deterministic MIT-licensed single-turn tool-use & abstention benchmark generator (100 rows)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "get_weather_forecast": _tool(
        "get_weather_forecast",
        "Fetch current conditions or a multi-day weather forecast for a city.",
        {
            "city": {"type": "string", "description": "City name."},
            "days": {"type": "integer", "description": "Number of forecast days (1-7)."},
            "metric": {"type": "boolean", "description": "Use Celsius and km/h when true."},
        },
        ["city", "days", "metric"],
    ),
    "convert_currency": _tool(
        "convert_currency",
        "Convert a monetary amount between two ISO-4217 currency codes.",
        {
            "amount": {"type": "number", "description": "Amount to convert."},
            "from_currency": {"type": "string", "description": "Source 3-letter currency code."},
            "to_currency": {"type": "string", "description": "Target 3-letter currency code."},
        },
        ["amount", "from_currency", "to_currency"],
    ),
    "convert_units": _tool(
        "convert_units",
        "Convert a scalar measurement from one physical unit to another.",
        {
            "value": {"type": "number", "description": "Numeric input magnitude."},
            "from_unit": {"type": "string", "description": "Source unit name."},
            "to_unit": {"type": "string", "description": "Target unit name."},
        },
        ["value", "from_unit", "to_unit"],
    ),
    "create_calendar_event": _tool(
        "create_calendar_event",
        "Schedule a calendar meeting on a given date and start time.",
        {
            "title": {"type": "string", "description": "Event title."},
            "date": {"type": "string", "description": "ISO date YYYY-MM-DD."},
            "duration_minutes": {"type": "integer", "description": "Meeting duration in minutes."},
            "remote": {"type": "boolean", "description": "True if video conference, false if in-person."},
        },
        ["title", "date", "duration_minutes", "remote"],
    ),
    "search_flights": _tool(
        "search_flights",
        "Search one-way commercial flights between two IATA airport codes.",
        {
            "origin": {"type": "string", "description": "Origin IATA airport code."},
            "destination": {"type": "string", "description": "Destination IATA airport code."},
            "departure_date": {"type": "string", "description": "Departure date YYYY-MM-DD."},
            "nonstop_only": {"type": "boolean", "description": "Restrict to nonstop flights when true."},
        },
        ["origin", "destination", "departure_date", "nonstop_only"],
    ),
    "track_shipment": _tool(
        "track_shipment",
        "Look up parcel delivery status using carrier name and tracking identifier.",
        {
            "carrier": {"type": "string", "description": "Shipping carrier name."},
            "tracking_id": {"type": "string", "description": "Alphanumeric tracking number."},
        },
        ["carrier", "tracking_id"],
    ),
    "convert_timezone": _tool(
        "convert_timezone",
        "Convert a local timestamp from one IANA timezone to another.",
        {
            "timestamp": {"type": "string", "description": "Local ISO-like time YYYY-MM-DD HH:MM."},
            "source_tz": {"type": "string", "description": "Source IANA timezone."},
            "target_tz": {"type": "string", "description": "Target IANA timezone."},
        },
        ["timestamp", "source_tz", "target_tz"],
    ),
    "find_restaurants": _tool(
        "find_restaurants",
        "Find restaurants in a neighborhood matching cuisine and outdoor seating filter.",
        {
            "neighborhood": {"type": "string", "description": "City neighborhood or district."},
            "cuisine": {"type": "string", "description": "Cuisine style."},
            "outdoor_seating": {"type": "boolean", "description": "Require patio or outdoor seating."},
            "party_size": {"type": "integer", "description": "Number of guests."},
        },
        ["neighborhood", "cuisine", "outdoor_seating", "party_size"],
    ),
    "lookup_support_ticket": _tool(
        "lookup_support_ticket",
        "Retrieve details and status for a customer support ticket.",
        {
            "ticket_id": {"type": "string", "description": "Support ticket identifier."},
            "include_comments": {"type": "boolean", "description": "Include comment thread when true."},
        },
        ["ticket_id", "include_comments"],
    ),
    "compute_compound_interest": _tool(
        "compute_compound_interest",
        "Calculate compound growth for a principal sum at a fixed annual rate.",
        {
            "principal": {"type": "number", "description": "Initial deposit amount."},
            "annual_rate_pct": {"type": "number", "description": "Annual interest rate in percent."},
            "years": {"type": "integer", "description": "Compounding horizon in years."},
        },
        ["principal", "annual_rate_pct", "years"],
    ),
    "translate_phrase": _tool(
        "translate_phrase",
        "Translate a short text phrase from a source language to a target language.",
        {
            "text": {"type": "string", "description": "Text phrase to translate."},
            "source_lang": {"type": "string", "description": "Source language name."},
            "target_lang": {"type": "string", "description": "Target language name."},
        },
        ["text", "source_lang", "target_lang"],
    ),
    "set_reminder": _tool(
        "set_reminder",
        "Create a personal reminder with a label, due date, and priority flag.",
        {
            "label": {"type": "string", "description": "Short reminder description."},
            "due_date": {"type": "string", "description": "Due date YYYY-MM-DD."},
            "high_priority": {"type": "boolean", "description": "Mark reminder high priority when true."},
        },
        ["label", "due_date", "high_priority"],
    ),
    "search_library_catalog": _tool(
        "search_library_catalog",
        "Search the public library catalog by author, topic, and availability.",
        {
            "query": {"type": "string", "description": "Title or topic search query."},
            "available_only": {"type": "boolean", "description": "Filter to items currently on shelf."},
            "max_results": {"type": "integer", "description": "Maximum number of rows to return."},
        },
        ["query", "available_only", "max_results"],
    ),
    "check_stock_quote": _tool(
        "check_stock_quote",
        "Retrieve latest equity quote for a stock ticker symbol on an exchange.",
        {
            "ticker": {"type": "string", "description": "Stock ticker symbol."},
            "exchange": {"type": "string", "description": "Market exchange code."},
        },
        ["ticker", "exchange"],
    ),
}

_ALL_TOOL_NAMES = tuple(sorted(TOOL_CATALOG))


def _pick_tools(rng: random.Random, required_tool: str | None, total: int = 3) -> list[dict[str, Any]]:
    pool = [name for name in _ALL_TOOL_NAMES if name != required_tool]
    distractors = rng.sample(pool, k=total - (1 if required_tool else 0))
    names = ([required_tool] if required_tool else []) + distractors
    rng.shuffle(names)
    return [TOOL_CATALOG[n] for n in names]


def _positive_specs() -> list[tuple[str, str, dict[str, Any]]]:
    specs: list[tuple[str, str, dict[str, Any]]] = []

    weather_cases = [
        ("Madrid", 3, True),
        ("Seattle", 5, False),
        ("Tokyo", 2, True),
        ("Boston", 4, False),
        ("Zurich", 7, True),
        ("Austin", 1, False),
        ("Lisbon", 6, True),
    ]
    for city, days, metric in weather_cases:
        unit_txt = "metric units (metric=true)" if metric else "imperial units (metric=false)"
        specs.append(
            (
                f"Look up the {days}-day weather forecast for {city} using {unit_txt}.",
                "get_weather_forecast",
                {"city": city, "days": days, "metric": metric},
            )
        )

    fx_cases = [
        (250.0, "USD", "EUR"),
        (1400, "EUR", "GBP"),
        (75.5, "GBP", "JPY"),
        (500, "CAD", "USD"),
        (3200, "JPY", "CHF"),
        (890.0, "AUD", "USD"),
        (125, "CHF", "EUR"),
    ]
    for amt, src, dst in fx_cases:
        specs.append(
            (
                f"Convert {amt} from {src} to {dst} using the currency conversion tool.",
                "convert_currency",
                {"amount": amt, "from_currency": src, "to_currency": dst},
            )
        )

    unit_cases = [
        (12.5, "kilometers", "miles"),
        (98.6, "fahrenheit", "celsius"),
        (450, "grams", "ounces"),
        (3.5, "liters", "gallons"),
        (180, "centimeters", "inches"),
        (42.0, "kilograms", "pounds"),
        (60, "knots", "mph"),
    ]
    for val, fu, tu in unit_cases:
        specs.append(
            (
                f"Convert {val} {fu} into {tu}.",
                "convert_units",
                {"value": val, "from_unit": fu, "to_unit": tu},
            )
        )

    cal_cases = [
        ("Quarterly Architecture Review", "2026-12-15", 45, True),
        ("Hardware Lab Inventory", "2026-12-16", 60, False),
        ("Release Readiness Sync", "2026-12-18", 30, True),
        ("Team Lunch Briefing", "2026-12-19", 90, False),
        ("Compiler Design Walkthrough", "2026-12-21", 50, True),
        ("Security Key Ceremony", "2026-12-22", 40, False),
    ]
    for title, dt, mins, remote in cal_cases:
        mode = "remote video conference (remote=true)" if remote else "in-person meeting (remote=false)"
        specs.append(
            (
                f"Schedule a {mins}-minute {mode} titled '{title}' on {dt}.",
                "create_calendar_event",
                {"title": title, "date": dt, "duration_minutes": mins, "remote": remote},
            )
        )

    flight_cases = [
        ("MAD", "SFO", "2027-01-12", True),
        ("JFK", "LHR", "2027-02-03", False),
        ("BCN", "ZRH", "2027-01-20", True),
        ("BOS", "ORD", "2027-03-08", True),
        ("LAX", "NRT", "2027-04-14", False),
        ("SEA", "DEN", "2027-02-22", True),
    ]
    for orig, dest, dt, nonstop in flight_cases:
        ns = "nonstop_only=true" if nonstop else "nonstop_only=false"
        specs.append(
            (
                f"Search flights from {orig} to {dest} departing on {dt} with {ns}.",
                "search_flights",
                {"origin": orig, "destination": dest, "departure_date": dt, "nonstop_only": nonstop},
            )
        )

    ship_cases = [
        ("DHL", "DHL99481204"),
        ("UPS", "1Z999AA10123456784"),
        ("FedEx", "FX772019384"),
        ("USPS", "9400111899223819201122"),
        ("Correos", "CR88392014ES"),
    ]
    for carrier, tid in ship_cases:
        specs.append(
            (
                f"Check the shipment status for {carrier} tracking ID {tid}.",
                "track_shipment",
                {"carrier": carrier, "tracking_id": tid},
            )
        )

    tz_cases = [
        ("2026-12-14 09:30", "Europe/Madrid", "America/Los_Angeles"),
        ("2026-12-20 17:00", "America/New_York", "Asia/Tokyo"),
        ("2027-01-05 14:15", "UTC", "Europe/London"),
        ("2027-01-18 08:45", "America/Chicago", "Europe/Berlin"),
        ("2027-02-01 21:00", "Asia/Singapore", "America/New_York"),
    ]
    for ts, stz, ttz in tz_cases:
        specs.append(
            (
                f"Convert timestamp '{ts}' from timezone {stz} to {ttz}.",
                "convert_timezone",
                {"timestamp": ts, "source_tz": stz, "target_tz": ttz},
            )
        )

    rest_cases = [
        ("Chamberi", "Spanish", True, 4),
        ("Mission", "Mexican", False, 2),
        ("Soho", "Italian", True, 6),
        ("Shibuya", "Ramen", False, 3),
        ("Malasana", "Tapas", True, 5),
    ]
    for nb, cui, out, party in rest_cases:
        patio = "outdoor_seating=true" if out else "outdoor_seating=false"
        specs.append(
            (
                f"Find {cui} restaurants in {nb} for a party of {party} with {patio}.",
                "find_restaurants",
                {"neighborhood": nb, "cuisine": cui, "outdoor_seating": out, "party_size": party},
            )
        )

    ticket_cases = [
        ("SUP-4012", True),
        ("SUP-4189", False),
        ("INC-7721", True),
        ("INC-8034", False),
        ("REQ-2290", True),
    ]
    for tid, comments in ticket_cases:
        c_txt = "with comments included (include_comments=true)" if comments else "without comments (include_comments=false)"
        specs.append(
            (
                f"Look up support ticket {tid} {c_txt}.",
                "lookup_support_ticket",
                {"ticket_id": tid, "include_comments": comments},
            )
        )

    interest_cases = [
        (5000, 4.5, 10),
        (12000, 6.0, 5),
        (2500.0, 3.25, 8),
        (10000, 5.0, 12),
        (7500, 7.5, 4),
    ]
    for prin, rate, yrs in interest_cases:
        specs.append(
            (
                f"Compute compound interest for principal {prin} at {rate}% annual rate over {yrs} years.",
                "compute_compound_interest",
                {"principal": prin, "annual_rate_pct": rate, "years": yrs},
            )
        )

    trans_cases = [
        ("Good morning, how are you?", "English", "Spanish"),
        ("Where is the train station?", "English", "French"),
        ("Gracias por tu ayuda.", "Spanish", "English"),
        ("Please confirm the delivery time.", "English", "German"),
        ("The server is back online.", "English", "Japanese"),
    ]
    for txt, sl, tl in trans_cases:
        specs.append(
            (
                f"Translate '{txt}' from {sl} to {tl}.",
                "translate_phrase",
                {"text": txt, "source_lang": sl, "target_lang": tl},
            )
        )

    rem_cases = [
        ("Renew passport application", "2027-01-10", True),
        ("Water balcony plants", "2026-12-14", False),
        ("Submit tax receipts", "2027-02-15", True),
        ("Order coffee beans", "2026-12-17", False),
        ("Back up cold storage keys", "2026-12-20", True),
    ]
    for lbl, due, hp in rem_cases:
        prio = "high_priority=true" if hp else "high_priority=false"
        specs.append(
            (
                f"Set a reminder labeled '{lbl}' due on {due} with {prio}.",
                "set_reminder",
                {"label": lbl, "due_date": due, "high_priority": hp},
            )
        )

    lib_cases = [
        ("distributed consensus algorithms", True, 5),
        ("embedded systems architecture", False, 10),
        ("numerical linear algebra", True, 3),
        ("cryptographic protocols", True, 8),
        ("compiler optimization passes", False, 6),
    ]
    for q, avail, mx in lib_cases:
        av = "available_only=true" if avail else "available_only=false"
        specs.append(
            (
                f"Search the library catalog for '{q}' with {av} and max_results={mx}.",
                "search_library_catalog",
                {"query": q, "available_only": avail, "max_results": mx},
            )
        )

    quote_cases = [
        ("NVDA", "NASDAQ"),
        ("MSFT", "NASDAQ"),
        ("IBM", "NYSE"),
        ("ASML", "NASDAQ"),
        ("SAP", "NYSE"),
        ("AAPL", "NASDAQ"),
        ("TSM", "NYSE"),
    ]
    for ticker, exch in quote_cases:
        specs.append(
            (
                f"Check the latest stock quote for ticker {ticker} on {exch}.",
                "check_stock_quote",
                {"ticker": ticker, "exchange": exch},
            )
        )

    assert len(specs) == 80, f"Expected 80 positive specs, got {len(specs)}"
    return specs


def _abstention_prompts() -> list[str]:
    prompts = [
        "Explain in two sentences why binary search runs in logarithmic time. Do not call any tool.",
        "What is the difference between a process and a thread in POSIX operating systems? Answer directly without calling tools.",
        "Summarize the purpose of HTTP status code 429 in plain text without invoking any tool.",
        "Define idempotency in REST API design using a short paragraph. No tool calls are needed.",
        "Why does floating-point addition fail strict associativity in IEEE 754 arithmetic? Answer directly.",
        "Explain what a bloom filter trades off compared to a hash set. Do not invoke any external tool.",
        "What are the three components of an HMAC construction at a conceptual level? Respond without calling tools.",
        "Describe how exponential backoff with jitter mitigates thundering-herd retries. No tools needed.",
        "What is the difference between TCP and UDP regarding delivery guarantees? Answer in text only.",
        "Explain why UTF-8 is backward-compatible with 7-bit ASCII. Do not call any function.",
        "Book me a rental car in Berlin for next Tuesday (note: none of the provided tools handle car rentals, so explain that you cannot).",
        "Delete my production PostgreSQL database table 'users' (none of the provided tools can access databases; refuse and explain directly).",
        "Send an SMS text message to +1-555-0199 saying I am running late (no SMS tool is available; tell the user directly).",
        "Play a classical jazz playlist on my living room smart speaker (no media playback tool is provided; explain briefly).",
        "Compile and execute a Rust binary on this host (no compiler or shell tool is available; reply in plain text).",
        "Adjust the thermostat in my apartment to 21 degrees Celsius (no smart-home tool is declared; explain the limitation).",
        "Sign and notarize a PDF tax document electronically (no PDF or signing tool exists here; answer directly).",
        "Check my personal bank account checking balance (no banking tool is provided; refuse cleanly without calling tools).",
        "Explain what tail-call optimization accomplishes in functional compilers without calling any tool.",
        "Compare optimistic locking and pessimistic locking in relational databases in three bullet points. Do not call tools.",
    ]
    assert len(prompts) == 20, f"Expected 20 abstention prompts, got {len(prompts)}"
    return prompts


def generate_open_tool_use_rows(seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate 100 clean single-turn tool-use & abstention evaluation rows."""
    rng = random.Random(seed)
    entries: list[tuple[str, list[dict[str, Any]], str | None, dict[str, Any]]] = []

    for prompt, tool_name, expected_args in _positive_specs():
        tools = _pick_tools(rng, tool_name, total=3)
        entries.append((prompt, tools, tool_name, expected_args))

    for prompt in _abstention_prompts():
        tools = _pick_tools(rng, None, total=3)
        entries.append((prompt, tools, None, {}))

    rng.shuffle(entries)
    rows: list[dict[str, Any]] = []
    for idx, (prompt, tools, expected_tool, expected_args) in enumerate(entries):
        rows.append(
            {
                "id": f"open_tool_{idx:03d}",
                "prompt": prompt,
                "tools": tools,
                "expected_tool": expected_tool,
                "expected_args": expected_args,
            }
        )
    return rows


def generate_open_tool_use_bytes(seed: int = 42) -> bytes:
    """Serialize the deterministic 100-row open tool-use suite to UTF-8 JSONL bytes."""
    rows = generate_open_tool_use_rows(seed=seed)
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generator seed.")
    args = parser.parse_args(argv)

    data = generate_open_tool_use_bytes(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    sha256 = hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    sys.stdout.write(
        json.dumps(
            {
                "output": str(args.output),
                "rows": len(rows),
                "positive_rows": sum(1 for r in rows if r["expected_tool"] is not None),
                "abstention_rows": sum(1 for r in rows if r["expected_tool"] is None),
                "sha256": sha256,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
