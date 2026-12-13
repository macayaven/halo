"""Conservative, user-derived constraints for the Studio hardware verifier."""

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from piguard.bringup.shuttle_build import LCD_ADDRESS, LCD_BUS, LCD_OWNER, RGB_PINS

# Prefer concrete hardware terms or clearly requested capabilities. Ranking can
# consider looser goal terms, but a word such as 'status' must not demand a part.
PART_TERMS = {
    "adc": r"adc|analog(?:ue)? (?:input|dial)|potentiometers?|(?:threshold|analog) dial|knobs?",
    "button": r"push[ -]?buttons?|buttons?|e[ -]?stop|kill switch",
    "buzzer": r"buzzers?|beep(?:s|ing)?",
    "dht11": r"dht11|temperature|humidity",
    "hcsr04": r"hc[ -]?sr04|ultrasonic(?: sensor)?s?|sonar|distance",
    "lcd1602": r"(?:i2c )?(?:lcd(?:1602)?|screens?|displays?)",
    "led": r"leds?|indicator lights?",
    "mfrc522": r"mfrc522|rfid|badge readers?",
    "motor_l293d": r"l293d|dc motors?|(?<!stepper )motors?",
    "mpu6050": r"mpu6050|imus?|accelerometers?|gyroscopes?",
    "pir": r"pir(?: sensors?)?|(?:motion|presence|occupancy)(?: sensors?| detectors?| detection| sensing| is detected)?",
    "relay": r"relays?",
    "servo_sg90": r"(?:sg90 )?servos?|sg90",
    "stepper_28byj48": r"28byj[ -]?48|steppers?",
}
_QUANTITY = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_QUANTITY_TERM = r"a|an|one|two|three|four|five|[1-9]\d?"
_NEGATION = re.compile(
    r"\b(?:no|without|exclude|omit|skip|avoid|drop|remove|do not use|don't use)\s+"
    r"(?:(?:a|an|any|the)\s+)?(?:(?:separate|independent|additional|extra|dedicated|spare)\s+)*$"
)
_DETECTION_VERB = re.compile(
    r"\b(?:detect|detects|detecting|sense|senses|sensing|monitor|monitoring)\s+(?:human\s+)?$"
)
_STORED_LOCATION = (
    r"(?:unused|unconnected|off (?:the|this) (?:board|build)|"
    r"(?:in|inside) (?:the |my |our )?(?:(?:parts|kit) )?(?:bag|box|drawer))\b"
)
_LEAVE_PART = re.compile(
    rf"\b(?:leave|keep)\s+(?:(?:the|my|our|a|an|any|{_QUANTITY_TERM})\s+)*(?:(?:spare|extra|backup)\s+)?$"
)
_LEAVE_PART_AFTER = re.compile(
    r"^\s*(?:,\s*)?(?:(?:which|that)\s+)?(?:"
    r"(?:i|we|you)\s+(?:(?:prefer to|would rather|can|may|should|could|will)\s+)?(?:leave|keep)\s+|"
    r"(?:can|may|should|could|will)\s+(?:stay|remain|be left|be kept)\s+)"
    rf"(?:it\s+)?{_STORED_LOCATION}"
)
_DISPLAY = r"(?:i2c\s+)?(?:lcd(?:1602)?|screen|display)"
_CONSOLE = rf"(?:feedback )?console(?:'s)? {_DISPLAY}"
_PROJECT_QUALIFIER = re.compile(
    r"\b(?:(?:separate|independent|stand[- ]?alone|dedicated|project|second|additional|another|new)\s+)+$"
)
_CONSOLE_DETERMINER = r"\s+(?:the\s+)?(?:(?:existing|installed|built-in)\s+)?"
_CONSOLE_PREFIX = r"(?:feedback\s+)?console(?:'s)?\s+$"
_CONSOLE_USE = re.compile(rf"\b(?:reuse|share|use|using|on|onto|via){_CONSOLE_DETERMINER}$")
_CONSOLE_USE_NEGATION = (
    rf"\b(?:do not (?:use|reuse|share)|don't (?:use|reuse|share)|never (?:use|reuse|share)|"
    rf"avoid using|without){_CONSOLE_DETERMINER}"
)
_NEGATED_CONSOLE_ROLE = re.compile(rf"{_CONSOLE_USE_NEGATION}{_CONSOLE_PREFIX}")
_KEEP_CONSOLE = re.compile(rf"\b(?:keep|leave|preserve|retain){_CONSOLE_DETERMINER}{_CONSOLE_PREFIX}")
_KEEP_OPERATING_CONSOLE = re.compile(rf"\b(?:keep|leave|preserve|retain){_CONSOLE_DETERMINER}{_CONSOLE}$")
_CONSOLE_LABEL = re.compile(rf"\b{_CONSOLE_PREFIX}")
_PRESERVED_CONSOLE = re.compile(
    r"^\s+(?:(?:must|should|can|will)\s+)?(?:stay|stays|remain|remains)\s+(?:installed|unchanged|reserved|at\b)"
)
_OPERATING_CONSOLE = re.compile(r"^\s+(?:running|active|operating)\b")
_CONSOLE_PROJECT_USE = re.compile(
    r"^\s+(?:(?:at|on)\s+(?:address\s+)?0x[0-9a-f]{2}\s+)?"
    r"(?:to (?:show|display|report)|for (?:the )?(?:project (?:output|readout)|showing|displaying)|"
    r"as (?:the )?project (?:display|readout))\b"
)
_CONSOLE_PARALLEL = re.compile(rf"\b(?:at the same time as|in parallel with)\s+(?:the\s+)?{_CONSOLE}\b")
_DISPLAY_ADDRESS = re.compile(r"^\s+(?:at|on|to)\s+(?:address\s+)?(0x[0-9a-f]{2})\b")
LCD_ADDRESS_RANGE = {*range(0x20, 0x28), *range(0x38, 0x40)}
LCD_UNCONFIRMED_ALTERNATIVES = (0x26, 0x3F)
_FIXED_ADDRESS = re.compile(
    r"\b(?:fixed (?:i2c )?address|address (?:is )?fixed|non[- ]readdressable|"
    r"(?:lcd|display|screen) (?:is )?fixed (?:at|to|on) (?:address )?0x[0-9a-f]{2}|"
    r"(?:address|lcd|display|screen) (?:cannot|can not|must not) be (?:changed|moved|readdressed)|"
    r"(?:do not|don't) (?:change|move|readdress) (?:the |its )?(?:i2c )?address|"
    r"must (?:stay|remain|be) (?:at|on) (?:address )?0x[0-9a-f]{2}|"
    r"only (?:works|supports|responds) (?:at|on) (?:address )?0x[0-9a-f]{2}|"
    r"(?:do not|don't|must not) readdress (?:the )?(?:second|new|added|project) (?:i2c )?(?:lcd|display|screen))\b"
)
_ADDED_DISPLAY = re.compile(rf"\b(?:second|additional|another|new|project)\s+{_DISPLAY}\b")
_NUMBERED_I2C = re.compile(r"\b(?:i2c\s*(?:bus\s*)?|bus\s+)([0-9]+)\b")
_REPLACED_CHOICE = re.compile(r"\binstead of\b")
_FIXED_PIN = re.compile(
    r"\b(?:must (?:stay|remain|use)|fixed pin|do not (?:move|change)|don't (?:move|change)|no pin substitutions)\b"
)
_SERVO_PWM_PINS = {12, 18, 19}
_SEPARATE_DISPLAY_ROLES = re.compile(
    rf"\b(?:one|a)\s+{_DISPLAY}\s+for\s+(?P<first>[\w -]{{1,32}}?)\s+"
    rf"(?:and\s+|,\s*)(?:one|an?other|a separate)\s+(?:{_DISPLAY}\s+)?for\s+"
    r"(?P<second>[\w -]{1,32}?)(?:[.!?,]|$)"
)


def _is_optional(before: str, after: str) -> bool:
    return bool(
        _LEAVE_PART_AFTER.match(after) or (_LEAVE_PART.search(before) and re.match(rf"^\s+{_STORED_LOCATION}", after))
    )


def _is_console_reservation(before: str, after: str) -> bool:
    return bool(
        (_KEEP_CONSOLE.search(before) or (_CONSOLE_LABEL.search(before) and _PRESERVED_CONSOLE.match(after)))
        and not _CONSOLE_PROJECT_USE.match(after)
    )


def _lcd_intent(
    text: str, mentions: list[re.Match], count: int, exact_count: bool
) -> tuple[int, bool, str | None, list[str], int | None, bool]:
    consoles = [
        m
        for m in re.finditer(rf"\b(?:{_CONSOLE}|console\.lcd)\b", text)
        if not re.search(rf"{_CONSOLE_USE_NEGATION}$", text[: m.start()])
    ]
    projects = [m for m in mentions if _PROJECT_QUALIFIER.search(text[: m.start()])]
    shares_console = any(
        _CONSOLE_USE.search(text[: m.start()])
        or re.match(r"^\s*,?\s*(?:shared with|for use by)\b", text[m.end() :])
        or _CONSOLE_PROJECT_USE.match(text[m.end() :])
        for m in consoles
    ) or bool(re.search(rf"\bshared\s+{_DISPLAY}\b", text))
    second = any(re.search(r"\b(?:second|additional|another|new)\s+$", text[: m.start()]) for m in projects)
    running_console = any(
        _KEEP_OPERATING_CONSOLE.search(text[: m.end()]) and _OPERATING_CONSOLE.match(text[m.end() :]) for m in consoles
    )
    roles_match = _SEPARATE_DISPLAY_ROLES.search(text)
    separate_roles = len(re.findall(rf"\b(?:one|a)\s+{_DISPLAY}\b", text)) >= 2
    roles = [roles_match["first"].strip(), roles_match["second"].strip()] if roles_match else []
    # A retained console is reserved hardware. Bind it as a project role only when the brief uses it
    # for the project, or when two simultaneous display roles are explicitly requested.
    both = (bool(consoles) or shares_console) and (
        count > 1
        or separate_roles
        or bool(roles)
        or (second and running_console)
        or (bool(projects) and (shares_console or bool(_CONSOLE_PARALLEL.search(text))))
    )
    if separate_roles or roles or (second and (both or not consoles)) or (both and count < 2):
        count, exact_count = max(count, 2), True
    if both:
        placement = "console_and_independent"
    elif projects or count > 1:
        placement = "independent"
    elif consoles or shares_console:
        placement = "shared_console"
    else:
        placement = None

    def address_of(items: list[re.Match]) -> int | None:
        return next(
            (int(address[1], 16) for m in items if (address := _DISPLAY_ADDRESS.match(text[m.end() :]))),
            None,
        )

    address = address_of(projects)
    if address is None:
        candidates = [m for m in mentions if not any(c.start() <= m.start() < c.end() for c in consoles)]
        address = address_of(candidates if placement in {"independent", "console_and_independent"} else mentions)
    conflict = placement in {"independent", "console_and_independent"} and address == LCD_ADDRESS
    return count, exact_count, placement, roles, address, conflict


def describe_requirements(
    brief: str,
    kit: Iterable[str],
    *,
    latest_edit: str | None = None,
    lcd_address_options: list[int] | None = None,
) -> dict[str, Any]:
    """Record explicit kit, part counts, role constraints and prohibitions from the brief."""
    text = brief.casefold().replace("’", "'")
    inventory = Counter(str(part).strip().lower() for part in kit if str(part).strip())
    required = []
    excluded = []
    console_address_conflict = False
    newest = latest_edit.casefold().replace("’", "'") if latest_edit else ""
    latest = describe_requirements(latest_edit, inventory.elements()) if latest_edit else None
    parts_only = bool(
        re.search(
            r"\b(?:only\s+use|use\s+only|using\s+only)\b|\bonly\s+(?:the|these|my|selected|listed)\b",
            text,
        )
    )
    for device_type, terms in PART_TERMS.items():
        matches = list(re.finditer(rf"\b(?:{terms})\b", text))
        asserted, explicitly_negated = [], False
        for match in matches:
            before, after = text[: match.start()], text[match.end() :]
            if _NEGATION.search(before):
                explicitly_negated = True
            elif (
                (
                    device_type == "lcd1602"
                    and (_NEGATED_CONSOLE_ROLE.search(before) or _is_console_reservation(before, after))
                )
                or (
                    device_type == "pir"
                    and match[0] in {"motion", "presence", "occupancy"}
                    and not (_DETECTION_VERB.search(before) and not re.match(r"\s+(?:of|from)\b", after))
                )
                or _is_optional(before, after)
            ):
                continue
            else:
                asserted.append(match)
        if explicitly_negated and not asserted:
            excluded.append(device_type)
        if not asserted:
            continue
        counts = []
        exact_count = False
        for match in asserted:
            quantity = re.search(
                rf"(?<!-)\b({_QUANTITY_TERM})\s+(?:(?:independent|separate|distinct|shared)\s+)?$",
                text[: match.start()],
            )
            if quantity:
                label = quantity[1]
                counts.append(int(label) if label.isdecimal() else _QUANTITY[label])
                prefix = text[: quantity.start()]
                exact_count |= label not in {"a", "an"} and not re.search(r"\b(?:at least|minimum of)\s+$", prefix)
        count = max(counts, default=1)
        placement = None
        requested_roles = []
        required_address = None
        gpio_choices = set()
        for match in asserted:
            gpio = re.match(
                r"\s+(?:(?:wired|connected)\s+)?(?:on|to|at)\s+(?:bcm|gpio)\s*(\d{1,2})\b"
                r"(?:\s+or\s+(?:(?:bcm|gpio)\s*)?(\d{1,2})\b)?",
                text[match.end() :],
            )
            if gpio:
                gpio_choices.update(int(value) for value in gpio.groups() if value is not None)
        if device_type == "lcd1602":
            count, exact_count, placement, requested_roles, required_address, console_address_conflict = _lcd_intent(
                text,
                asserted,
                count,
                exact_count,
            )
        required.append(
            {
                "device_type": device_type,
                "count": count,
                "count_explicit": bool(counts or count > 1),
                "exact_count": exact_count,
                "placement": placement,
                "requested_roles": requested_roles,
                "required_address": required_address,
                "gpio_choices": sorted(gpio_choices),
            }
        )
    address_locked = any(
        _FIXED_ADDRESS.search(clause) and (not re.search(_CONSOLE, clause) or _ADDED_DISPLAY.search(clause))
        for clause in re.split(r"[.!?;]", text)
    )
    requested_i2c_buses = sorted({int(bus) for bus in _NUMBERED_I2C.findall(_REPLACED_CHOICE.split(text, 1)[0])})
    if latest:
        additions = {item["device_type"]: item for item in latest["required"]}
        exclusions = set(latest["excluded"])
        merged = {item["device_type"]: item for item in required if item["device_type"] not in exclusions}
        for part, addition in additions.items():
            previous = merged.get(part)
            if previous:
                placement = addition["placement"] or previous["placement"]
                if (
                    previous["placement"] == "console_and_independent"
                    and placement == "independent"
                    and _ADDED_DISPLAY.search(newest)
                ):
                    placement = previous["placement"]
                if addition["placement"] == "shared_console" and previous["placement"] == "console_and_independent":
                    placement = previous["placement"]
                addition = {
                    **addition,
                    "count": addition["count"] if addition["count_explicit"] else previous["count"],
                    "exact_count": addition["exact_count"] if addition["count_explicit"] else previous["exact_count"],
                    "placement": placement,
                    "requested_roles": addition["requested_roles"] or previous["requested_roles"],
                    "required_address": (
                        previous["required_address"]
                        if addition["placement"] == "shared_console" and placement == "console_and_independent"
                        else addition["required_address"] or previous["required_address"]
                    ),
                    "gpio_choices": addition["gpio_choices"] or previous["gpio_choices"],
                }
            merged[part] = addition
        required = list(merged.values())
        excluded = sorted((set(excluded) - additions.keys()) | exclusions)
        parts_only = parts_only or latest["parts_only"]
        latest_lcd = additions.get("lcd1602")
        if latest_lcd and latest_lcd["required_address"] is not None and latest_lcd["placement"] != "shared_console":
            address_locked = latest["lcd_address_fixed"]
            console_address_conflict = (
                merged["lcd1602"]["placement"] in {"console_and_independent", "independent"}
                and latest_lcd["required_address"] == LCD_ADDRESS
            )
        elif "lcd1602" in exclusions:
            console_address_conflict = False
        else:
            address_locked |= latest["lcd_address_fixed"]
        if latest["requested_i2c_buses"]:
            requested_i2c_buses = latest["requested_i2c_buses"]
    pins_locked = bool(_FIXED_PIN.search(text) or _FIXED_PIN.search(newest))
    for item in required:
        choices = set(item["gpio_choices"])
        item["adaptable_console_gpio"] = bool(choices and choices.issubset(RGB_PINS) and not pins_locked)
    return {
        "version": "studio-hardware-1",
        "kit_counts": dict(inventory),
        "required": sorted(required, key=lambda item: item["device_type"]),
        "excluded": excluded,
        "console_address_conflict": console_address_conflict,
        "lcd_address_fixed": address_locked,
        "lcd_address_options": sorted(set(lcd_address_options)) if lcd_address_options is not None else None,
        "requested_i2c_buses": requested_i2c_buses,
        "parts_only": parts_only,
    }


def independent_lcd_addresses(requirements: dict[str, Any]) -> tuple[int, ...]:
    """List usable addresses for one added LCD while reserving the console address."""
    lcd = next((item for item in requirements["required"] if item["device_type"] == "lcd1602"), None)
    if not lcd:
        return ()
    if any(bus != LCD_BUS for bus in requirements.get("requested_i2c_buses", [])):
        return ()
    declared = requirements.get("lcd_address_options")
    placement = (lcd["placement"], lcd["count"])
    if placement != ("console_and_independent", 2) and not (
        placement == ("independent", 1) and declared is not None and requirements["console_address_conflict"]
    ):
        return ()
    required_address = lcd["required_address"]
    if required_address is not None and not requirements["console_address_conflict"]:
        choices = (required_address,)
    elif requirements.get("lcd_address_fixed"):
        return ()
    else:
        choices = LCD_UNCONFIRMED_ALTERNATIVES if declared is None else tuple(declared)
    return tuple(
        address
        for address in choices
        if address in LCD_ADDRESS_RANGE and address != LCD_ADDRESS and (declared is None or address in declared)
    )


def lcd_address_adaptation(pinout: dict[str, Any], requirements: dict[str, Any]) -> dict[str, Any] | None:
    """Describe a verified console conflict resolution carried by the saved design."""
    if not requirements.get("console_address_conflict"):
        return None
    lcds = [device for device in pinout.get("devices", []) if device.get("device_type") == "lcd1602"]
    requested = next((item for item in requirements["required"] if item["device_type"] == "lcd1602"), None)
    if not requested or len(lcds) != requested["count"] or any(device.get("i2c_bus") != LCD_BUS for device in lcds):
        return None
    console = next((device for device in lcds if device.get("shared_with") == LCD_OWNER), None)
    project = next((device for device in lcds if not device.get("shared_with")), None)
    if not project or (
        requested["placement"] == "console_and_independent" and (not console or console.get("address") != LCD_ADDRESS)
    ):
        return None
    address = project.get("address")
    reported = requirements.get("lcd_address_options")
    if (
        address not in LCD_ADDRESS_RANGE
        or address == LCD_ADDRESS
        or (reported is not None and address not in reported)
    ):
        return None
    return {
        "console_address": LCD_ADDRESS,
        "project_address": address,
        "i2c_bus": LCD_BUS,
        "compatibility": "declared" if reported is not None else "confirmation_needed",
    }


def check_requirements(
    requirements: dict[str, Any],
    devices: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Report coverage independently of electrical checks."""
    coverage, violations = [], []
    for requested in requirements["required"]:
        part, count, placement = requested["device_type"], requested["count"], requested["placement"]
        relevant = [device for device in devices if device["device_type"] == part]
        names = [device["name"] for device in relevant]
        if part == "lcd1602":
            shares_console = any(device.get("shared_with") == LCD_OWNER for device in relevant)
            independent = {
                device["address"]
                for device in relevant
                if device.get("i2c_bus") == LCD_BUS and device["address"] not in (None, LCD_ADDRESS)
            }
            available = {
                "console_and_independent": int(shares_console) + len(independent),
                "independent": len(independent),
                "shared_console": int(shares_console),
                None: int(shares_console) + len(independent),
            }[placement]
            if placement == "console_and_independent":
                names = [
                    device["name"]
                    for device in relevant
                    if device["address"] in independent or device.get("shared_with") == LCD_OWNER
                ]
        else:
            available = len(relevant)
        roles = {}
        for role in requested["requested_roles"]:
            role_words = set(re.findall(r"[a-z0-9]+", role)) - {"a", "the"}
            if role_words == {"temperature"}:
                role_words = {"temp"}
            for device in relevant:
                if device["name"] in roles.values():
                    continue
                binding = f"{device['name']} {device['params'].get('requested_role', '')}".lower().replace(
                    "temperature", "temp"
                )
                if role_words.issubset(re.findall(r"[a-z0-9]+", binding)):
                    roles[role] = device["name"]
                    break
        address = requested["required_address"]
        adapting_address = (
            part == "lcd1602"
            and requirements["console_address_conflict"]
            and not requirements.get("lcd_address_fixed")
        )
        address_candidates = (
            relevant
            if placement in {None, "shared_console"}
            else [device for device in relevant if device["address"] != LCD_ADDRESS]
        )
        address_met = (
            adapting_address or address is None or any(device["address"] == address for device in address_candidates)
        )
        if part == "lcd1602":
            reported_options = requirements.get("lcd_address_options")
            if reported_options is not None and independent - set(reported_options):
                address_met = False
            bus_met = all(bus == LCD_BUS for bus in requirements.get("requested_i2c_buses", []))
        else:
            bus_met = True
        allowed_gpio = set(requested["gpio_choices"])
        bound_gpio = {pin for device in relevant for pin in device["pins"].values()}
        replacement_gpio = bound_gpio - set(RGB_PINS)
        if part == "servo_sg90":
            replacement_gpio &= _SERVO_PWM_PINS
        adapting_gpio = requested["adaptable_console_gpio"] and bool(replacement_gpio)
        gpio_met = not allowed_gpio or bool(allowed_gpio & bound_gpio) or adapting_gpio
        bound_count = len(relevant) if placement != "console_and_independent" else available
        count_met = available >= count and (not requested["exact_count"] or bound_count == count)
        covered = (
            count_met and len(roles) == len(requested["requested_roles"]) and address_met and bus_met and gpio_met
        )
        changed = covered and (adapting_address or adapting_gpio)
        status = "changed" if changed else "covered" if covered else "unmet"
        detail = None
        if changed and adapting_address:
            addresses = ", ".join(f"0x{value:02x}" for value in sorted(independent))
            detail = f"Use {addresses} for the additional LCD. The console keeps 0x{LCD_ADDRESS:02x}."
        if changed and adapting_gpio:
            original = " or BCM ".join(str(pin) for pin in sorted(allowed_gpio))
            replacement = ", BCM ".join(str(pin) for pin in sorted(replacement_gpio))
            detail = f"Use BCM {replacement}. The feedback console reserves BCM {original}."
        if not covered:
            if requested["exact_count"] and bound_count > count:
                detail = f"The brief requests exactly {count} {part} component(s); this design includes {bound_count}."
            elif not bus_met:
                detail = "The feedback console and the independent display use I²C1 on BCM 2/3."
            elif not address_met:
                if part == "lcd1602" and reported_options is not None and independent - set(reported_options):
                    detail = "The project LCD uses an address outside its reported address options."
                else:
                    detail = f"The requested display address is 0x{address:02x} on I²C1."
            elif not gpio_met:
                gpio = " or ".join(str(pin) for pin in sorted(allowed_gpio))
                detail = f"The brief requires {part} on BCM {gpio}."
            elif available >= count and requested["requested_roles"]:
                missing = ", ".join(role for role in requested["requested_roles"] if role not in roles)
                detail = f"Assign distinct display bindings for the requested roles: {missing}."
            elif placement in {"console_and_independent", "independent"}:
                detail = f"The request needs {count} simultaneous displays. Use distinct compatible addresses on I²C1; the console occupies 0x{LCD_ADDRESS:02x}."
            elif placement == "shared_console":
                detail = f"The request calls for a role explicitly shared with {LCD_OWNER} at 0x{LCD_ADDRESS:02x}."
            else:
                detail = f"The request needs {count} {part} component(s); this design includes {available}."
            violations.append({"rule": "UNMET_REQUIREMENT", "message": detail})
        coverage.append({**requested, "status": status, "bindings": names, "roles": roles, "detail": detail})
    allowed = {item["device_type"] for item in requirements["required"]}
    for part in sorted({device["device_type"] for device in devices}):
        if part in requirements["excluded"] or (requirements["parts_only"] and allowed and part not in allowed):
            violations.append(
                {"rule": "PART_EXCLUDED_BY_BRIEF", "message": f"The brief excludes {part} from this build."}
            )
    return coverage, violations
