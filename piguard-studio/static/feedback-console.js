// The LCD has one backlight. Status colors belong to the separate RGB LED.
export const LCD_BACKLIGHT = "#1e3a8a";
export const FEEDBACK_STATES = {
  BLUE: { led: "#3b82f6", label: "BLUE: Connected", lcd: ["PIGUARD LINKED", "CONSOLE READY"] },
  YELLOW: { led: "#f59e0b", label: "YELLOW: Wire", lcd: ["STEP 1: WIRE PIN", "VERIFYING..."] },
  GREEN: { led: "#22c55e", label: "GREEN: Pass", lcd: ["OK: STEP PASS", "ADVANCE NEXT"] },
  RED: { led: "#ef4444", label: "RED: Alert", lcd: ["ALERT: REWIRE", "CHECK CONNECTION"] },
};

export function feedbackLedMode(status) {
  if (status === "COMPLETE") return "GREEN";
  return Object.hasOwn(FEEDBACK_STATES, status) ? status : "YELLOW";
}

export function defaultConsoleWiringFindings(steps = [], verifiedProfile = false) {
  const conflicts = [];
  const cautions = [];
  if (verifiedProfile) return { conflicts, cautions };
  const projectPins = new Set(steps.flatMap((step) => step.expected_pins || []));
  const overlappingPins = [5, 6, 13].filter((pin) => projectPins.has(pin));
  const projectI2cSteps = steps.filter((step) => step.bus === "i2c");
  if (overlappingPins.length) {
    const pins = new Intl.ListFormat("en-US").format(overlappingPins.map(String));
    conflicts.push(`This build and the default feedback console’s status LED both use BCM ${pins}.`);
  }
  const isSharedLcd = (step) => step.device_type === "lcd1602" && step.shared_with === "console.lcd" &&
    Number(step.i2c_address) === 0x27;
  const sharedLcd = projectI2cSteps.some(isSharedLcd);
  const atConsoleAddress = projectI2cSteps.find((step) => !isSharedLcd(step) && Number(step.i2c_address) === 0x27);
  if (atConsoleAddress) {
    conflicts.push("The project and the console display both use I²C 0x27.");
    if (atConsoleAddress.device_type === "lcd1602") {
      cautions.push("If this is the same physical LCD, its acknowledgment cannot verify a second display.");
    }
    cautions.push("Separate devices on this bus need distinct addresses.");
  } else if (projectI2cSteps.length && !sharedLcd) {
    cautions.push("The default console LCD can appear as an unexpected I²C address 0x27 during this project’s checks.");
  }
  return { conflicts, cautions };
}

export function defaultConsoleConflictNote(steps, verifiedProfile) {
  const { conflicts, cautions } = defaultConsoleWiringFindings(steps, verifiedProfile);
  const messages = [...conflicts, ...cautions];
  if (!messages.length) return "";
  return `${messages.join(" ")} Choose Interactive practice with this setup.`;
}

export function consoleConflictGuidance(violations = []) {
  const conflicts = violations.filter(({ rule, owner }) =>
    owner === "console.rgb" || owner === "console.lcd" || owner === "i2c1" ||
    /^(?:FEEDBACK_)?CONSOLE_/.test(rule || ""),
  );
  if (!conflicts.length) return null;
  return {
    messages: [...new Set(conflicts.map(({ message }) => message).filter(Boolean))],
    guidance: "Ask for a different GPIO pin or I²C address. On the bench console, keep BCM 5, 6 and 13 for the RGB LED. Reuse the onboard 0x27 LCD for project display.",
  };
}
