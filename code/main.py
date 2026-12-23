import csv
import glob
import math
import os
from datetime import datetime
from pathlib import Path
from time import sleep

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "edge_ai_model.pkl"
CSV_PATH = PROJECT_ROOT / "logs" / "sensor_data.csv"
FEATURE_COLUMNS = ["Temperature(C)", "Current(A)", "MQ2_Gas", "Vibration"]
CSV_COLUMNS = [
    "DateTime",
    "Temperature(C)",
    "Current(A)",
    "MQ2_Raw",
    "Vibration",
    "Prediction",
    "Motor",
]
PREDICTION_VALUES = {"NORMAL": 0, "WARNING": 1, "FAULT": 2}


def load_model():
    import joblib

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run python code/train_model.py first."
        )

    model = joblib.load(MODEL_PATH)
    if getattr(model, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ValueError("The saved model does not accept the four expected features.")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None and list(feature_names) != FEATURE_COLUMNS:
        raise ValueError(
            "The saved model feature order does not match the sensor feature order."
        )
    return model


def initialize_hardware():
    hardware = {
        "motor_in1": None,
        "motor_in2": None,
        "vibration": None,
        "current_sensor": None,
        "gas_sensor": None,
        "temperature_file": None,
        "oled": None,
        "i2c": None,
    }

    try:
        from gpiozero import DigitalInputDevice, OutputDevice
    except Exception as exc:
        print(f"GPIO initialization failed; motor control is unavailable: {exc}")
    else:
        try:
            hardware["motor_in1"] = OutputDevice(23, initial_value=False)
            hardware["motor_in2"] = OutputDevice(24, initial_value=False)
            print("Motor GPIO initialized (BCM 23 and BCM 24).")
        except Exception as exc:
            print(f"Motor GPIO initialization failed: {exc}")
            close_devices(hardware, ("motor_in1", "motor_in2"))

        try:
            hardware["vibration"] = DigitalInputDevice(18, pull_up=False)
            print("Vibration input initialized (BCM 18).")
        except Exception as exc:
            print(f"Vibration sensor initialization failed: {exc}")

    try:
        import board
        import busio
        import adafruit_ads1x15.ads1115 as ADS
        from adafruit_ads1x15.analog_in import AnalogIn

        hardware["i2c"] = busio.I2C(board.SCL, board.SDA)
        ads = ADS.ADS1115(hardware["i2c"])
        hardware["current_sensor"] = AnalogIn(ads, ADS.P0)
        hardware["gas_sensor"] = AnalogIn(ads, ADS.P1)
        print("ADS1115 initialized (A0=current, A1=MQ-2).")
    except Exception as exc:
        print(f"ADS1115 initialization failed; analog readings are unavailable: {exc}")

    try:
        temperature_devices = glob.glob("/sys/bus/w1/devices/28*/w1_slave")
        if not temperature_devices:
            raise FileNotFoundError("No DS18B20 device found under the 1-Wire bus.")
        hardware["temperature_file"] = Path(temperature_devices[0])
        print(f"DS18B20 found at {hardware['temperature_file']}.")
    except Exception as exc:
        print(f"DS18B20 initialization failed: {exc}")

    try:
        from luma.core.interface.serial import i2c
        from luma.oled.device import sh1106

        hardware["oled"] = sh1106(i2c(port=1, address=0x3C))
        print("OLED initialized (I2C bus 1, address 0x3C).")
    except Exception as exc:
        print(f"OLED initialization failed; display output is unavailable: {exc}")

    return hardware


def read_temperature(temperature_file):
    if temperature_file is None:
        raise RuntimeError("DS18B20 is unavailable.")

    lines = temperature_file.read_text(encoding="ascii").splitlines()
    if len(lines) < 2 or not lines[0].strip().endswith("YES"):
        raise RuntimeError("DS18B20 checksum is missing or invalid.")

    temperature_marker = "t="
    if temperature_marker not in lines[1]:
        raise ValueError("DS18B20 response does not contain a temperature.")

    temperature = float(lines[1].split(temperature_marker, 1)[1]) / 1000.0
    if not math.isfinite(temperature):
        raise ValueError("DS18B20 returned a non-finite temperature.")
    return temperature


def _read_component(name, component, read_value):
    if component is None:
        print(f"{name} reading unavailable.")
        return None

    try:
        value = read_value(component)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("reading is not finite")
        return value
    except Exception as exc:
        print(f"{name} read failed: {exc}")
        return None


def read_sensors(hardware):
    temperature = _read_component(
        "DS18B20",
        hardware["temperature_file"],
        read_temperature,
    )
    current_voltage = _read_component(
        "ACS712",
        hardware["current_sensor"],
        lambda sensor: sensor.voltage,
    )
    gas_reading = _read_component(
        "MQ-2",
        hardware["gas_sensor"],
        lambda sensor: abs(int(sensor.value)),
    )
    vibration = _read_component(
        "SW420",
        hardware["vibration"],
        lambda sensor: int(sensor.value),
    )

    current = None
    if current_voltage is not None:
        current = abs((current_voltage - 2.50) / 0.066)
        if current < 0.10:
            current = 0.0
        if not math.isfinite(current):
            print("ACS712 calculation failed: current is not finite.")
            current = None

    return {
        "Temperature(C)": temperature,
        "Current(A)": current,
        "MQ2_Gas": gas_reading,
        "Vibration": vibration,
    }


def predict_status(model, readings):
    if model is None:
        return "FAULT"
    values = []
    try:
        for column in FEATURE_COLUMNS:
            value = readings.get(column)
            if value is None:
                return "FAULT"
            value = float(value)
            if not math.isfinite(value):
                return "FAULT"
            values.append(value)
    except (TypeError, ValueError, OverflowError) as exc:
        print(f"Invalid sensor readings; entering FAULT state: {exc}")
        return "FAULT"

    try:
        import pandas as pd

        features = pd.DataFrame(
            [values],
            columns=FEATURE_COLUMNS,
        )
        prediction = str(model.predict(features)[0]).strip().upper()
        if prediction not in PREDICTION_VALUES:
            raise ValueError(f"Unexpected model prediction: {prediction!r}")
        return prediction
    except Exception as exc:
        print(f"Model prediction failed; entering FAULT state: {exc}")
        return "FAULT"


def control_motor(hardware, should_run):
    motor_in1 = hardware["motor_in1"]
    motor_in2 = hardware["motor_in2"]
    if motor_in1 is None or motor_in2 is None:
        print("Motor control unavailable; verify the motor driver and GPIO wiring.")
        return "UNAVAILABLE"

    try:
        if should_run:
            motor_in1.on()
            motor_in2.off()
            return "RUN"
        motor_in1.off()
        motor_in2.off()
        return "STOP"
    except Exception as exc:
        print(f"Motor control failed; attempting to de-energize both outputs: {exc}")
        stop_motor(hardware)
        return "STOP_FAILED"


def stop_motor(hardware):
    for name in ("motor_in1", "motor_in2"):
        device = hardware.get(name)
        if device is not None:
            try:
                device.off()
            except Exception as exc:
                print(f"Could not switch off {name}: {exc}")


def close_devices(hardware, names=None):
    device_names = names or (
        "motor_in1",
        "motor_in2",
        "vibration",
        "current_sensor",
        "gas_sensor",
        "i2c",
        "oled",
    )
    for name in device_names:
        device = hardware.get(name)
        if device is not None:
            try:
                close_method = getattr(device, "close", None)
                if callable(close_method):
                    close_method()
                elif callable(getattr(device, "cleanup", None)):
                    device.cleanup()
                elif name == "i2c":
                    device.deinit()
            except Exception as exc:
                print(f"Could not close {name}: {exc}")
            hardware[name] = None


def display_readings(hardware, readings, status, motor_status):
    display = hardware["oled"]
    if display is None:
        return

    try:
        from luma.core.render import canvas

        temperature = readings["Temperature(C)"]
        current = readings["Current(A)"]
        gas = readings["MQ2_Gas"]
        vibration = readings["Vibration"]
        with canvas(display) as draw:
            draw.text((0, 0), f"P:{status[:4]} M:{motor_status[:4]}", fill="white")
            draw.text(
                (0, 12),
                f"T:{temperature:.1f}C" if temperature is not None else "T:--",
                fill="white",
            )
            draw.text(
                (0, 24),
                f"I:{current:.2f}A" if current is not None else "I:--",
                fill="white",
            )
            draw.text((0, 36), f"G:{gas:.0f}" if gas is not None else "G:--", fill="white")
            draw.text(
                (0, 48),
                f"V:{vibration:.0f}" if vibration is not None else "V:--",
                fill="white",
            )
    except Exception as exc:
        print(f"OLED update failed: {exc}")


def publish_to_thingspeak(readings, status):
    api_key = os.getenv("THINGSPEAK_WRITE_API_KEY")
    if not api_key:
        print("ThingSpeak disabled: THINGSPEAK_WRITE_API_KEY is not set.")
        return

    if any(readings.get(column) is None for column in FEATURE_COLUMNS):
        print("ThingSpeak update skipped because one or more sensor readings are invalid.")
        return

    fields = {
        "api_key": api_key,
        "field1": round(readings["Temperature(C)"], 1),
        "field2": round(readings["MQ2_Gas"]),
        "field3": int(readings["Vibration"]),
        "field4": round(readings["Current(A)"], 2),
        "field5": PREDICTION_VALUES[status],
    }
    try:
        response = requests.post(
            "https://api.thingspeak.com/update",
            data=fields,
            timeout=10,
        )
        response.raise_for_status()
        response_body = response.text.strip()
        if not response_body or int(response_body) == 0:
            raise RuntimeError("ThingSpeak rejected the update.")
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        print(f"ThingSpeak update failed: {exc}")


def log_readings(readings, status, motor_status):
    row = [
        datetime.now().astimezone().isoformat(timespec="seconds"),
        round(readings["Temperature(C)"], 1)
        if readings["Temperature(C)"] is not None
        else "",
        round(readings["Current(A)"], 2)
        if readings["Current(A)"] is not None
        else "",
        round(readings["MQ2_Gas"])
        if readings["MQ2_Gas"] is not None
        else "",
        int(readings["Vibration"])
        if readings["Vibration"] is not None
        else "",
        status,
        motor_status,
    ]

    try:
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_header = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
        with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if write_header:
                writer.writerow(CSV_COLUMNS)
            writer.writerow(row)
    except (OSError, csv.Error, TypeError, ValueError) as exc:
        print(f"CSV logging failed: {exc}")


def main():
    hardware = initialize_hardware()
    try:
        model = load_model()
        print(f"Model loaded from {MODEL_PATH}.")
    except Exception as exc:
        model = None
        print(f"Model unavailable; motor will remain stopped: {exc}")

    try:
        while True:
            readings = read_sensors(hardware)
            status = predict_status(model, readings)
            motor_status = control_motor(hardware, status != "FAULT")

            print("-" * 32)
            print(f"Prediction  : {status}")
            print(f"Motor       : {motor_status}")
            for name in FEATURE_COLUMNS:
                print(f"{name:14}: {readings[name]}")

            display_readings(hardware, readings, status, motor_status)
            publish_to_thingspeak(readings, status)
            log_readings(readings, status, motor_status)
            sleep(15)
    except KeyboardInterrupt:
        print("Program stopped by user.")
    finally:
        stop_motor(hardware)
        close_devices(hardware)


if __name__ == "__main__":
    main()
