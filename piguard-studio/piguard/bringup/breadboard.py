"""Signal identities and locations on the Studio project breadboard."""

from typing import Any, TypedDict

BCM_TO_PHYS = {
    2: 3,
    3: 5,
    4: 7,
    5: 29,
    6: 31,
    7: 26,
    8: 24,
    9: 21,
    10: 19,
    11: 23,
    12: 32,
    13: 33,
    14: 8,
    15: 10,
    16: 36,
    17: 11,
    18: 12,
    19: 35,
    20: 38,
    21: 40,
    22: 15,
    23: 16,
    24: 18,
    25: 22,
    26: 37,
    27: 13,
}
_FIRST_PROJECT_COLUMN = 22
_LAST_COLUMN = 63
_PROJECT_COLUMNS = _LAST_COLUMN - _FIRST_PROJECT_COLUMN + 1


class ProjectSignal(TypedDict):
    name: str
    bcm: int
    physPin: int | None


def build_breadboard_layout(signals_by_step: list[list[ProjectSignal]]) -> list[dict[str, Any]]:
    """Lay out complete footprints on separate terminal strips in each bank."""
    layout: list[dict[str, Any]] = [{"slot": None, "routes": []} for _ in signals_by_step]
    placed_steps = [
        (idx, [signal for signal in signals if signal["physPin"] is not None])
        for idx, signals in enumerate(signals_by_step)
        if any(signal["physPin"] is not None for signal in signals)
    ]
    if not placed_steps:
        return layout

    def widths_for(pitch: int, min_width: int) -> list[int]:
        return [max(min_width, (len(signals) - 1) * pitch + 1) for _, signals in placed_steps]

    def pair_widths(widths: list[int]) -> list[int]:
        return [max(widths[i : i + 2]) for i in range(0, len(widths), 2)]

    lead_pitch = 2
    widths = widths_for(lead_pitch, 5)
    banks = pair_widths(widths)
    if sum(banks) > _PROJECT_COLUMNS:
        lead_pitch = 1
        widths = widths_for(lead_pitch, 3)
        banks = pair_widths(widths)

    spare = max(0, _PROJECT_COLUMNS - sum(banks) - 1)
    pair_gaps = max(1, len(banks) - 1)
    previous_tap: dict[int, dict[str, int | str]] = {}
    col = _FIRST_PROJECT_COLUMN
    for i, (step_idx, signals) in enumerate(placed_steps):
        bank_idx = i // 2
        if i and i % 2 == 0:
            previous_margin = round((bank_idx - 1) * spare / pair_gaps)
            col += banks[bank_idx - 1] + round(bank_idx * spare / pair_gaps) - previous_margin
        if col + widths[i] - 1 > _LAST_COLUMN:
            continue

        top = i % 2 == 0
        slot = {
            "col": col,
            "width": widths[i],
            "compRow": "c" if top else "h",
            "wireRow": "e" if top else "f",
            "bank": "top" if top else "bottom",
        }
        routes = []
        for position, signal in enumerate(signals):
            pin = signal["physPin"]
            shared_source = previous_tap.get(pin)
            dest_col = col + position * lead_pitch
            breakout = {"col": (pin + 1) // 2, "row": "a" if pin % 2 else "j"}
            routes.append(
                {
                    "signal": signal,
                    "source": shared_source or breakout,
                    "sourceKind": "project" if shared_source else "breakout",
                    "destination": {"col": dest_col, "row": slot["wireRow"]},
                }
            )
            previous_tap[pin] = {"col": dest_col, "row": "a" if top else "j"}
        layout[step_idx] = {"slot": slot, "routes": routes}
    return layout
