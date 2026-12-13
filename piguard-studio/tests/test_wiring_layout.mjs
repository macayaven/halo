import assert from "node:assert/strict";
import test from "node:test";
import * as layout from "../static/wiring-layout.js";

test("breakout preserves all forty physical positions", () => {
  const { getBreakoutSlot } = layout;
  for (let col = 1; col <= 20; col++) {
    const odd = col * 2 - 1;
    const even = col * 2;
    for (const [tap, rows] of [["breakout", "ef"], ["console", "bi"], ["project", "aj"]]) {
      assert.deepEqual(getBreakoutSlot(odd, tap), { col, row: rows[0] });
      assert.deepEqual(getBreakoutSlot(even, tap), { col, row: rows[1] });
    }
  }
  assert.deepEqual(getBreakoutSlot(3), { col: 2, row: "e" });
  for (const pin of [0, 41, -1, 2.5, "3", null, undefined]) {
    assert.throws(() => getBreakoutSlot(pin), RangeError);
  }
  for (const usage of ["GPIO", "constructor", null]) {
    assert.throws(() => getBreakoutSlot(3, usage), RangeError);
  }
});

test("project signals preserve the role and separate the physical pin from its BCM ID", () => {
  const { getProjectSignals } = layout;
  const signals = [
    { physPin: 11, bcm: 17, name: "in1" },
    { physPin: 15, bcm: 22, name: "in2" },
    { physPin: 22, bcm: 25, name: "en" },
  ];
  assert.deepEqual(getProjectSignals({ signals, expected_pins: [17, 22, 25] }), signals);
  assert.deepEqual(getProjectSignals({ signals: [], shared_with: "console.lcd" }), []);
});

test("legacy snapshots retain GPIO or I2C labels without inventing jumper locations", () => {
  const { getProjectSignals } = layout;
  assert.deepEqual(getProjectSignals({ expected_pins: [5, 6, 51] }), [
    { physPin: null, bcm: 5, name: null },
    { physPin: null, bcm: 6, name: null },
    { physPin: null, bcm: 51, name: null },
  ]);
  assert.deepEqual(getProjectSignals({ bus: "i2c", i2c_address: "0x48" }), [
    { physPin: 3, bcm: 2, name: "SDA" },
    { physPin: 5, bcm: 3, name: "SCL" },
  ]);
  assert.deepEqual(getProjectSignals({ bus: "i2c", shared_with: "console.lcd" }), []);
});
