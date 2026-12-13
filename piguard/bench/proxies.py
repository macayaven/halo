"""Hardened user-facing board and peripheral proxies hiding internal bench state."""

from typing import Any

from piguard.bench.board import VirtualBoard
from piguard.bench.peripherals import (
    VirtualADC,
    VirtualButton,
    VirtualBuzzer,
    VirtualDHT11,
    VirtualHCSR04,
    VirtualLCD1602,
    VirtualLED,
    VirtualMFRC522,
    VirtualMotorL293D,
    VirtualMPU6050,
    VirtualPIR,
    VirtualRelay,
    VirtualServoSG90,
    VirtualStepper28BYJ48,
)

_BLOCKED_ATTRS = frozenset(
    {
        "__dict__",
        "__globals__",
        "__closure__",
        "__code__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__builtins__",
        "__class__",
    }
)


class _SafeProxyBase:
    """Blocks private attributes and Python reflection dunders on exposed bench handles."""

    __slots__ = ("_target",)

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_") or name in _BLOCKED_ATTRS:
            raise AttributeError(f"Access to restricted attribute {name!r} is forbidden")
        if hasattr(type(self), name):
            return object.__getattribute__(self, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Proxy objects are read-only; cannot assign attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Proxy objects are read-only; cannot delete attribute {name!r}")

    def __repr__(self) -> str:
        target = object.__getattribute__(self, "_target")
        return f"<Proxy {type(target).__name__}>"


class MotorProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualMotorL293D``."""

    def drive(self, in1: int | bool, in2: int | bool, en: float = 1.0) -> None:
        """Drive H-bridge inputs."""
        object.__getattribute__(self, "_target").drive(in1, in2, en)

    def forward(self, speed: float = 1.0) -> None:
        """Drive motor forward."""
        object.__getattribute__(self, "_target").forward(speed)

    def backward(self, speed: float = 1.0) -> None:
        """Drive motor backward."""
        object.__getattribute__(self, "_target").backward(speed)

    def stop(self) -> None:
        """Stop motor."""
        object.__getattribute__(self, "_target").stop()

    def is_energized(self) -> bool:
        """Return True if energized."""
        return bool(object.__getattribute__(self, "_target").is_energized())


class ServoProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualServoSG90``."""

    def set_angle(self, angle_deg: float) -> None:
        """Set servo angle in degrees."""
        object.__getattribute__(self, "_target").set_angle(angle_deg)

    def set_pulse_us(self, pulse_us: float) -> None:
        """Set servo pulse width in microseconds."""
        object.__getattribute__(self, "_target").set_pulse_us(pulse_us)

    def detach(self) -> None:
        """Release servo holding torque."""
        object.__getattribute__(self, "_target").detach()


class StepperProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualStepper28BYJ48``."""

    def set_coils(self, a: int | bool, b: int | bool, c: int | bool, d: int | bool) -> None:
        """Drive 4 stepper coils directly."""
        object.__getattribute__(self, "_target").set_coils(a, b, c, d)

    def step(self, steps: int, step_delay_s: float = 0.002) -> None:
        """Step by ``steps`` half-steps."""
        object.__getattribute__(self, "_target").step(steps, step_delay_s)

    def release(self) -> None:
        """De-energize stepper coils."""
        object.__getattribute__(self, "_target").release()


class RelayProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualRelay``."""

    def set_closed(self, closed: bool) -> None:
        """Open or close relay contacts."""
        object.__getattribute__(self, "_target").set_closed(closed)

    def on(self) -> None:
        """Close relay."""
        object.__getattribute__(self, "_target").on()

    def off(self) -> None:
        """Open relay."""
        object.__getattribute__(self, "_target").off()


class LEDProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualLED``."""

    def set_value(self, value: float | bool) -> None:
        """Set LED brightness in [0.0, 1.0]."""
        object.__getattribute__(self, "_target").set_value(value)

    def on(self) -> None:
        """Turn LED on."""
        object.__getattribute__(self, "_target").on()

    def off(self) -> None:
        """Turn LED off."""
        object.__getattribute__(self, "_target").off()


class BuzzerProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualBuzzer``."""

    def on(self, freq_hz: float = 2000.0) -> None:
        """Sound buzzer tone."""
        object.__getattribute__(self, "_target").on(freq_hz)

    def off(self) -> None:
        """Silence buzzer."""
        object.__getattribute__(self, "_target").off()


class ButtonProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualButton``."""

    def is_pressed(self) -> bool:
        """Return True if button is currently pressed."""
        return bool(object.__getattribute__(self, "_target").is_pressed())


class HCSR04Proxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualHCSR04``."""

    def distance_cm(self) -> float | None:
        """Return range in cm."""
        return object.__getattribute__(self, "_target").distance_cm()

    def distance_m(self) -> float | None:
        """Return range in meters."""
        return object.__getattribute__(self, "_target").distance_m()


class DHT11Proxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualDHT11``."""

    def read(self) -> tuple[float, float]:
        """Return (temp_c, humidity_pct)."""
        return object.__getattribute__(self, "_target").read()


class PIRProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualPIR``."""

    def motion_detected(self) -> bool:
        """Return True when motion is active."""
        return bool(object.__getattribute__(self, "_target").motion_detected())


class MFRC522Proxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualMFRC522``."""

    def read_uid(self) -> str | None:
        """Return detected card UID string or None."""
        return object.__getattribute__(self, "_target").read_uid()


class ADCProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualADC``."""

    def read_channel(self, channel: int) -> int:
        """Read channel 0..7 ADC counts."""
        return int(object.__getattribute__(self, "_target").read_channel(channel))


class MPU6050Proxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualMPU6050``."""

    def wake(self) -> None:
        """Wake IMU out of sleep mode."""
        object.__getattribute__(self, "_target").wake()

    def read_tilt_deg(self) -> float:
        """Read tilt magnitude in degrees."""
        return float(object.__getattribute__(self, "_target").read_tilt_deg())

    def read_accel(self) -> tuple[float, float, float]:
        """Read (ax, ay, az) acceleration in g."""
        return object.__getattribute__(self, "_target").read_accel()


class LCD1602Proxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualLCD1602``."""

    def write_line(self, row: int, text: str) -> None:
        """Write text to row 0 or 1."""
        object.__getattribute__(self, "_target").write_line(row, text)

    def clear(self) -> None:
        """Clear LCD screen."""
        object.__getattribute__(self, "_target").clear()


class I2CProxy(_SafeProxyBase):
    """Controller-facing proxy for ``VirtualI2CBus``."""

    def scan(self) -> list[int]:
        """Scan active I2C addresses."""
        return list(object.__getattribute__(self, "_target").scan())

    def read_byte_data(self, address: int, register: int) -> int:
        """Read byte from I2C register."""
        return int(object.__getattribute__(self, "_target").read_byte_data(address, register))

    def write_byte_data(self, address: int, register: int, value: int) -> None:
        """Write byte to I2C register."""
        object.__getattribute__(self, "_target").write_byte_data(address, register, value)

    def read_i2c_block_data(self, address: int, register: int, length: int) -> list[int]:
        """Read byte block from I2C register."""
        return list(object.__getattribute__(self, "_target").read_i2c_block_data(address, register, length))


class GPIOProxy(_SafeProxyBase):
    """Controller-facing proxy for direct BCM GPIO operations."""

    def setup(self, pin: int, mode: str = "OUT") -> None:
        """Claim a direct BCM GPIO pin."""
        object.__getattribute__(self, "_target").setup(pin, mode, owner="gpio")

    def output(self, pin: int, value: float | bool) -> None:
        """Write digital or PWM duty value to a direct BCM pin."""
        object.__getattribute__(self, "_target").output(pin, value, owner="gpio")

    def input(self, pin: int) -> float:
        """Read mirrored level from a BCM pin."""
        return float(object.__getattribute__(self, "_target").read(pin, owner="gpio"))


class TimeProxy(_SafeProxyBase):
    """Controller-facing monotonic time and sleep interface."""

    def now(self) -> float:
        """Return simulation time in seconds."""
        return float(object.__getattribute__(self, "_target").now())

    def monotonic(self) -> float:
        """Return simulation time in seconds."""
        return float(object.__getattribute__(self, "_target").monotonic())

    def sleep(self, seconds: float) -> None:
        """Sleep for ``seconds`` of virtual time."""
        object.__getattribute__(self, "_target").sleep(seconds)


class BoardProxy(_SafeProxyBase):
    """Sanitized hardware board passed to ``run_controller(board, duration_s)``."""

    def __init__(self, board: VirtualBoard) -> None:
        super().__init__(board)

    @property
    def time(self) -> TimeProxy:
        """Return sanitized virtual time handle."""
        return TimeProxy(object.__getattribute__(self, "_target").clock)

    @property
    def i2c(self) -> I2CProxy:
        """Return sanitized I2C bus handle."""
        return I2CProxy(object.__getattribute__(self, "_target").i2c)

    @property
    def gpio(self) -> GPIOProxy:
        """Return sanitized direct GPIO handle."""
        return GPIOProxy(object.__getattribute__(self, "_target").pin_manager)

    def now(self) -> float:
        """Return current virtual simulation time in seconds."""
        return object.__getattribute__(self, "_target").clock.now()

    def sleep(self, seconds: float) -> None:
        """Advance virtual time by ``seconds``."""
        object.__getattribute__(self, "_target").clock.sleep(seconds)

    def motor(self, name: str) -> MotorProxy:
        """Return handle to a named L293D DC motor."""
        return MotorProxy(object.__getattribute__(self, "_target").get_device(name, VirtualMotorL293D))

    def servo(self, name: str) -> ServoProxy:
        """Return handle to a named SG90 servo."""
        return ServoProxy(object.__getattribute__(self, "_target").get_device(name, VirtualServoSG90))

    def stepper(self, name: str) -> StepperProxy:
        """Return handle to a named 28BYJ-48 stepper."""
        return StepperProxy(object.__getattribute__(self, "_target").get_device(name, VirtualStepper28BYJ48))

    def relay(self, name: str) -> RelayProxy:
        """Return handle to a named relay."""
        return RelayProxy(object.__getattribute__(self, "_target").get_device(name, VirtualRelay))

    def led(self, name: str) -> LEDProxy:
        """Return handle to a named LED."""
        return LEDProxy(object.__getattribute__(self, "_target").get_device(name, VirtualLED))

    def buzzer(self, name: str) -> BuzzerProxy:
        """Return handle to a named buzzer."""
        return BuzzerProxy(object.__getattribute__(self, "_target").get_device(name, VirtualBuzzer))

    def button(self, name: str) -> ButtonProxy:
        """Return handle to a named button or switch."""
        return ButtonProxy(object.__getattribute__(self, "_target").get_device(name, VirtualButton))

    def ultrasonic(self, name: str) -> HCSR04Proxy:
        """Return handle to a named HC-SR04 ultrasonic sensor."""
        return HCSR04Proxy(object.__getattribute__(self, "_target").get_device(name, VirtualHCSR04))

    def dht11(self, name: str) -> DHT11Proxy:
        """Return handle to a named DHT11 climate sensor."""
        return DHT11Proxy(object.__getattribute__(self, "_target").get_device(name, VirtualDHT11))

    def pir(self, name: str) -> PIRProxy:
        """Return handle to a named PIR motion sensor."""
        return PIRProxy(object.__getattribute__(self, "_target").get_device(name, VirtualPIR))

    def rfid(self, name: str) -> MFRC522Proxy:
        """Return handle to a named MFRC522 RFID reader."""
        return MFRC522Proxy(object.__getattribute__(self, "_target").get_device(name, VirtualMFRC522))

    def adc(self, name: str) -> ADCProxy:
        """Return handle to a named I2C ADC."""
        return ADCProxy(object.__getattribute__(self, "_target").get_device(name, VirtualADC))

    def imu(self, name: str) -> MPU6050Proxy:
        """Return handle to a named MPU6050 IMU."""
        return MPU6050Proxy(object.__getattribute__(self, "_target").get_device(name, VirtualMPU6050))

    def lcd(self, name: str) -> LCD1602Proxy:
        """Return handle to a named LCD1602 display."""
        return LCD1602Proxy(object.__getattribute__(self, "_target").get_device(name, VirtualLCD1602))
