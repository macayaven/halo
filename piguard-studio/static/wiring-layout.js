const BREAKOUT_ROWS = {
  breakout: "ef",
  console: "bi",
  project: "aj",
};

// The printed physical header ID selects a terminal strip. BCM numbers identify GPIO signals.
export function getBreakoutSlot(physicalPin, connection = "breakout") {
  if (!Number.isInteger(physicalPin) || physicalPin < 1 || physicalPin > 40) {
    throw new RangeError("Expected a Raspberry Pi physical header pin from 1 to 40");
  }
  if (!Object.hasOwn(BREAKOUT_ROWS, connection)) {
    throw new RangeError("Expected a breakout, console or project connection");
  }
  return {
    col: Math.ceil(physicalPin / 2),
    row: BREAKOUT_ROWS[connection][(physicalPin - 1) % 2],
  };
}

// Projects, practice and paired sessions all carry the server's wiring snapshot.
export function getProjectSignals(step) {
  if (Array.isArray(step.signals)) return step.signals;
  if (step.shared_with === "console.lcd") return [];
  if (step.bus === "i2c") {
    return [{ name: "SDA", bcm: 2, physPin: 3 }, { name: "SCL", bcm: 3, physPin: 5 }];
  }
  return (step.expected_pins || []).map((bcm) => ({ name: null, bcm, physPin: null }));
}
