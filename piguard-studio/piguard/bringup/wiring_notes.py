"""Device wiring guidance shared by the verifier, workbench, and PDF."""

from piguard.bringup.shuttle_build import LCD_OWNER

_DEVICE_NOTES = {
    "button": (
        "Provides a manual stop input.",
        "Check the stop input before energizing actuators.",
        "Check the configured input pull direction. Active-low switches go to GND and active-high switches to 3.3 V.",
    ),
    "lcd1602": (
        "Shows controller status, sensor readings, and alerts.",
        "Check the display before relying on its messages during testing.",
        "Confirm the backpack address and supply requirements. Use Pi-safe SDA and SCL pull-ups or a level shifter.",
    ),
    "dht11": (
        "Measures temperature and humidity.",
        "Check readings before testing thresholds or timed polling.",
        "Check module supply polarity and use a data pull-up to 3.3 V where required.",
    ),
    "hcsr04": (
        "Measures distance for proximity checks and motion cutoffs.",
        "Check the distance reading before enabling distance-controlled motion.",
        "Reduce the 5 V echo to 3.3 V with a voltage divider or level shifter before connecting it to Pi GPIO.",
    ),
    "pir": (
        "Detects motion for presence-based control.",
        "Allow the sensor to settle before checking a motion trigger.",
        "Check common GND, the assigned OUT pin, and that the module's output is safe for 3.3 V GPIO.",
    ),
    "mpu6050": (
        "Measures acceleration and rotation.",
        "Check the sensor response before relying on tilt or motion limits.",
        "Use Pi-safe I2C pull-ups and check the module's supply voltage and address.",
    ),
    "adc": (
        "Reads analog inputs such as a light sensor or threshold dial.",
        "Verify the usable input range before using readings for decisions.",
        "Keep analog inputs within the ADC's supply rails and use Pi-safe I2C pull-ups.",
    ),
    "mfrc522": (
        "Reads RFID badges over SPI.",
        "Confirm the reader responds before testing badge-gated behavior.",
        "Supply 3.3 V only and use 3.3 V logic for RC522. Connect common GND and the assigned chip select.",
    ),
    "relay": (
        "Switches a low-voltage external circuit.",
        "Check the inactive output before attaching the load.",
        "Keep load power disconnected while wiring. Check the module input level and common GND. Use low voltage only.",
    ),
    "buzzer": (
        "Makes controller or fault alerts audible.",
        "Check the alert before relying on it during a run.",
        "Check polarity and current. Use a driver if the buzzer exceeds the GPIO current rating.",
    ),
    "led": (
        "Shows controller or fault status on the breadboard.",
        "Check polarity and the visible signal before interpreting it.",
        "Fit a series resistor, typically 220-330 ohms, and verify LED polarity.",
    ),
    "servo_sg90": (
        "Positions a small linkage under controller control.",
        "Verify the signal and range before attaching a load to the servo.",
        "Use a suitable 5 V supply with common GND. Keep the linkage clear when first energizing the servo.",
    ),
    "motor_l293d": (
        "Controls DC motor speed and direction through an H-bridge.",
        "Check IN1, IN2 and EN with motor power disconnected.",
        "Use a motor-rated supply with common GND and an enable pulldown. Check the motor is secure before applying power.",
    ),
    "stepper_28byj48": (
        "Provides indexed rotation through four driver inputs.",
        "Verify the IN1-IN4 order before applying motor power.",
        "Use the ULN2003 driver and common GND. Never connect motor coils directly to Pi GPIO.",
    ),
}


def step_wiring_notes(device_type: str, *, shared_with: str | None = None) -> dict[str, str]:
    if device_type == "lcd1602" and shared_with == LCD_OWNER:
        notes = (
            "Uses the existing feedback display for project messages.",
            "Confirm that the shared display works before relying on project messages.",
            "Reuse the console LCD at 0x27 on I2C1. Keep SDA and SCL pull-ups at Pi-safe voltage.",
        )
    else:
        notes = _DEVICE_NOTES.get(
            device_type,
            (
                "Connects the component to the assigned Raspberry Pi interface.",
                "Check the connection before relying on the component.",
                "Verify the stated supply voltage, signal levels, and ground before powering the board.",
            ),
        )
    return dict(zip(("enables", "needed_for", "caution"), notes, strict=True))
