/* Plain-language context for captured VirtualPiBench signals. */
const REPLAY_PROJECT_GOALS = {
  blind_seismic_conveyor:
    "Keep the belt moving in normal conditions, pause before reversing after a tremor, and stop promptly when the emergency switch is pressed.",
  blind_dual_zone_vent:
    "Use the fan and damper to respond to heat and ventilation demand, then shut down safely when the test calls for a stop.",
  blind_optical_sentry_turret:
    "Respond to simulated motion and distance readings, then put the outputs in a safe state when readings drop out or the emergency stop is pressed.",
  blind_badge_stepper_dispenser:
    "Dispense items only after a valid badge scan and when the hopper has enough stock. Stop dispensing when the emergency switch is pressed.",
  hard_hbridge_shuttle:
    "Drive and stop a simulated shuttle, including pausing before changes in motor direction.",
  hard_coop_climate_cell:
    "Manage the simulated chamber climate while responding to changes in the sensors and stop controls.",
  hard_interlocked_workcell:
    "Respond to the simulated workcell inputs and put the outputs in a safe state when an interlock trips.",
};

const REPLAY_SIGNAL_MEANINGS = {
  en: "Motor drive command. 0% requests no drive and 100% is the maximum command.",
  polarity: "The drive direction as forward, reverse, or neutral.",
  speed: "Simulated speed on a normalized scale. The sign indicates the direction of travel.",
  position: "The simulator’s estimate of position in its own units.",
  distance_cm: "The simulated distance from the ultrasonic sensor profile, in centimetres.",
  temp_c: "The simulated chamber temperature in degrees Celsius. A sensor fault can prevent the program from reading this value.",
  humidity: "The simulated relative humidity as a percentage. A sensor fault can prevent the program from reading this value.",
  ch0: "The reading from analog input channel 0, in ADC counts.",
  angle_deg: "The servo angle recorded by the simulator in degrees.",
  tilt_deg: "The simulated tilt angle in degrees.",
  pulse_us: "The servo’s last configured control pulse width, in microseconds. The servo can be detached at this sample.",
  freq_hz: "The output frequency recorded by the simulator, in hertz.",
  value: "The percentage of each cycle during which the output is commanded on.",
  step_position: "The motor’s position in steps relative to its starting point.",
  steps_taken: "The cumulative number of steps the motor took during the run.",
  read_count: "The cumulative number of reads from this device.",
  toggle_count: "The cumulative number of times this output switched state.",
  in1: "The high or low state recorded on motor driver input 1.",
  in2: "The high or low state recorded on motor driver input 2.",
  pressed: "Whether the stop switch was pressed at this sample.",
  closed: "Whether the relay contact was closed at this sample.",
  active: "Whether the simulator recorded this output as active.",
  attached: "Whether the servo’s pulse-width modulation (PWM) signal was active at this sample.",
  awake: "Whether the motion sensor was awake at this sample.",
  motion: "Whether movement was present in the sensor’s simulated input at this sample.",
  energized: "Whether this output was energized at this sample.",
  uid: "The identifier reported by the badge reader at this sample.",
  line0: "The text on the first row of the status display.",
  line1: "The text on the second row of the status display.",
};

const REPLAY_CHECK_MEANINGS = {
  conveyor_fwd: "Belt moving forward",
  seismic_reverse: "Belt reversing after a tremor",
  lcd_seismic: "Tremor message on the display",
  conveyor_resume: "Belt resuming forward motion",
  first_rev: "First reversal",
  mid_fwd: "Forward motion between tremors",
  second_rev: "Second reversal",
  recover_after_estop: "Recovery after the emergency stop",
  turret_tracked: "Position response to simulated motion",
  damper_opened_high_aqi: "Damper opening under high ventilation demand",
  damper_opened: "Damper opening",
};

function replayChartOutcome(scenario, trace, provenance) {
  const draft = provenance?.submitted === false ? "The archive shows a bench draft with no controller submitted. " : "";
  if (!scenario) return `${draft}This scenario has no recorded outcome.`;
  if (scenario.error) {
    const startup = scenario.sim_time_s === 0;
    const prefix = startup ? "A startup error stopped the program before simulated time advanced."
      : "An execution error interrupted the recorded run.";
    const samples = startup && trace.length === 1 && trace[0].t === 0 ? " The trace only shows the initial state." : "";
    const error = String(scenario.error);
    const meaning = error.startsWith("NameError:") ? " Python tried to use a name that was undefined." : "";
    return `${draft}${prefix}${meaning}${samples} ${error}`;
  }
  if (scenario.timed_out) return `${draft}The program ran out of time before completing this test.`;

  const violations = Array.isArray(scenario.violations) ? scenario.violations : [];
  const failures = (scenario.expectations || []).filter(({ passed }) => passed === false);
  const findings = [];
  if (violations.some(({ code }) => code === "HBRIDGE_REVERSAL_NO_DEADTIME")) {
    findings.push("The motor reversed without waiting for the required pause.");
  }
  const otherViolations = violations.filter(({ code }) => code !== "HBRIDGE_REVERSAL_NO_DEADTIME");
  if (otherViolations.length) {
    const codes = [...new Set(otherViolations.map(({ code }) => code).filter(Boolean))].join(", ");
    const count = otherViolations.length;
    findings.push(`${count} safety violation${count === 1 ? "" : "s"} recorded${codes ? ` (${codes})` : ""}.`);
  } else if (!violations.length && scenario.crash_safe === false) {
    findings.push("The run recorded an unsafe shutdown.");
  }
  if (failures.length) {
    const labels = failures.map(({ name }) => REPLAY_CHECK_MEANINGS[name] || readableReplayId(name) || "Unnamed check");
    findings.push(`Missed ${failures.length === 1 ? "check" : "checks"}: ${labels.join(", ")}.`);
    if (failures.length === 1) {
      const { fraction, min_fraction: minimum, samples } = failures[0].info || {};
      if ([fraction, minimum, samples].every(Number.isFinite) && samples > 0) {
        const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
        findings.push(`The target was met in ${percent.format(fraction)} of ${samples} samples. The test required ${percent.format(minimum)}.`);
      } else {
        const detail = replayExpectationText(failures[0]);
        if (detail) findings.push(`${detail}.`);
      }
    }
  }
  if (findings.length) return draft + findings.join(" ");
  if (scenario.passed === true) return `${draft}Passed this scenario.`;
  if (scenario.passed === false) return `${draft}Did not pass this scenario. The capture has no recorded reason.`;
  return `${draft}No pass or fail result was recorded for this scenario.`;
}

function renderReplayChartContext(replay, scenario, scenarios, traces, names) {
  replayElement("arena-chart-project-name").textContent = replayTaskName(replay);
  const scenarioLabel = replayElement("arena-chart-scenario");
  scenarioLabel.textContent = scenario ? replayScenarioLabel(scenario.id) : "No recorded scenario";
  const project = replayElement("arena-chart-project");
  project.textContent = REPLAY_PROJECT_GOALS[replay.tier] || "A plain-language project goal is unavailable for this recording.";

  const labels = (replay.pinout_spec?.devices || []).map(({ device_id, name }) => replayDeviceLabel(device_id || name, replay.tier))
    .filter(Boolean);
  replayElement("arena-chart-parts").textContent = labels.join(", ") || "No parts were archived for this recording.";

  const outcomes = replayElement("arena-chart-outcomes");
  const provenance = [replay.provenance?.baseline, replay.provenance?.champion];
  outcomes.replaceChildren(...names.map((name, index) => {
    const item = document.createElement("li");
    const label = document.createElement("strong");
    label.textContent = name;
    item.append(label, " · ", replayChartOutcome(scenarios[index], traces[index], provenance[index]));
    return item;
  }));
}


const REPLAY_DEVICE_SIGNAL_MEANINGS = {
  blind_seismic_conveyor: {
    "buzzer.active": "On means the conveyor’s tilt alarm sounds. Off means it is silent.",
  },
  blind_dual_zone_vent: {
    "adc.ch0": "Ventilation demand in ADC counts. Higher counts indicate greater demand.",
    "relay.closed": "The relay switches the ventilation fan. On means the contact is closed and the fan is commanded on. Off means it is open.",
    "servo_sg90.angle_deg": "The angle of the damper in degrees, showing how far the vent opens or closes.",
  },
  blind_optical_sentry_turret: {
    "servo_sg90.angle_deg": "The positioning servo’s shaft angle in degrees during the simulated motion-response test.",
  },
  blind_badge_stepper_dispenser: {
    "adc.ch0": "Hopper level in ADC counts. Higher counts indicate more stock.",
    "stepper_28byj48.steps_taken": "The total number of dispenser motor steps since the run began. A rising count shows the motor stepping.",
    "mfrc522.uid": "The badge identifier in the reader’s simulated input when a badge is present.",
  },
};

function renderReplaySignalDescription(signal, replay) {
  const description = replayElement("arena-signal-description");
  description.textContent = "";
  if (!signal) return;
  const device = replay.pinout_spec?.devices?.find(({ device_id, name }) => (device_id || name) === signal.device);
  const typeAndField = `${device?.device_type}.${signal.field}`;
  description.textContent = REPLAY_DEVICE_SIGNAL_MEANINGS[replay.tier]?.[typeAndField]
    || REPLAY_SIGNAL_MEANINGS[signal.field]
    || `The recorded ${signal.name.toLowerCase()} value from ${replayDeviceLabel(signal.device, replay.tier)}.`;
}
