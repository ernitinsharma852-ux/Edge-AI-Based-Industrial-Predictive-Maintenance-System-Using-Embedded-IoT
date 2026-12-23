# Edge AI-Based Industrial Predictive Maintenance System Using Embedded IoT

A Raspberry Pi 4B prototype that samples motor temperature, current, gas, and
vibration sensors, classifies each complete reading with a scikit-learn Decision
Tree, and stops the motor outputs when the model reports `FAULT` or required
data/model hardware is unavailable. Readings are appended to a local CSV file
and can optionally be sent to ThingSpeak.

> **Safety:** This is a research and demonstration project, not a certified
> industrial safety controller. Use independent protective circuitry and
> qualified supervision. Software cannot guarantee a motor stop if GPIO, the
> motor driver, its power supply, or wiring has failed.

## Hardware

| Component | Purpose / connection used by the code |
| --- | --- |
| Raspberry Pi 4B | Edge processing and GPIO |
| ADS1115 ADC | A0: ACS712 analog output; A1: MQ-2 analog output |
| ACS712 | Current measurement through ADS1115 A0 |
| MQ-2 | Gas/smoke analog measurement through ADS1115 A1 |
| DS18B20 | Temperature via the Raspberry Pi 1-Wire interface |
| SW-420 vibration module | Digital output on BCM GPIO 18 |
| L298N motor driver | IN1 on BCM GPIO 23 and IN2 on BCM GPIO 24 |
| DC motor and suitable external supply | Motor under observation |
| SH1106 OLED | I2C bus 1, address `0x3C` |
| Moon Switch | Power supply for the 12V DC motor setup |


The ADS1115 and OLED share the I2C bus; use the correct ADS1115 address and
confirm it does not conflict with other devices. The program preserves the
existing BCM pin assignments. The ACS712 zero-current voltage and sensitivity
(`2.50 V` and `0.066 V/A`) are example calibration constants in `main.py` and
must be checked against the exact ACS712 variant and installation. The MQ-2
feature is the absolute ADS1115 raw ADC value; the training data and installed
sensor must use the same measurement scale.

Check every sensor and motor-driver datasheet before wiring. Raspberry Pi GPIO
is **not 5 V tolerant**. Ensure analog signals are within ADS1115 input limits,
share a suitable ground, and use appropriate power isolation and protection.
Enable I2C and 1-Wire in Raspberry Pi OS before running the application.

## Software

- Raspberry Pi OS on Raspberry Pi 4B
- Python 3.11 or newer (use a Raspberry Pi OS/Python build with compatible
  package wheels)
- I2C and 1-Wire enabled
- Python packages listed in `requirements.txt`
- Optional ThingSpeak channel and write API key

## Install

Run these commands from the project root on Raspberry Pi OS:

```bash
sudo apt update
sudo apt install -y python3-venv python3-gpiozero python3-lgpio
# Enable I2C and 1-Wire using: sudo raspi-config
# Select Interface Options, enable I2C and 1-Wire, then reboot if requested.
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Train the model on the same Python/scikit-learn environment used to run the
application. The saved scikit-learn model is a pickle artifact and may not be
compatible across different scikit-learn versions.

## Train and evaluate

From the project root:

```bash
python code/train_model.py
```

The script loads `dataset/predict_dataset.csv`, uses
`Temperature(C)`, `Current(A)`, `MQ2_Gas`, and `Vibration`, and predicts the
`Prediction` column. It prints accuracy, weighted precision, weighted recall,
weighted F1-score, per-class metrics, and the confusion matrix. The split is
stratified and reproducible. The trained model is written to
`models/edge_ai_model.pkl`. The hold-out metrics describe only this supplied
dataset and do not establish performance on independent machines or in
industrial operation.

## Smoke-test the saved model

From the project root, run:

```bash
python code/test_model.py
```

The script loads the saved model and uses one existing dataset row for each of
`NORMAL`, `WARNING`, and `FAULT`. It prints the feature readings and predicted
class; it does not access Raspberry Pi hardware or modify the dataset/model.
This is a smoke test, not an independent model evaluation.

## Run

Set the optional ThingSpeak write key in the shell; never put the real key in
source code or commit it:

```bash
export THINGSPEAK_WRITE_API_KEY="your_write_api_key"
python code/main.py
```

Omit the export to run without cloud updates. If a key has ever been committed
or otherwise exposed, revoke it and create a replacement in ThingSpeak.

The program creates `logs/sensor_data.csv` relative to the project root. Missing
or invalid sensor/model readings are logged as empty CSV cells, classified as
`FAULT`, and cause both motor control outputs to be switched off. Missing GPIO
or motor hardware is reported explicitly; in that case software cannot verify
or guarantee the physical motor state. `Ctrl+C` attempts to switch off both
outputs during shutdown.

ThingSpeak fields sent by the application are:

| Field | Value |
| --- | --- |
| 1 | Temperature in degrees Celsius |
| 2 | MQ-2 raw ADS1115 value |
| 3 | SW-420 digital value |
| 4 | ACS712 current in amperes |
| 5 | Prediction (`NORMAL` = 0, `WARNING` = 1, `FAULT` = 2) |

## Project layout

```text
code/
  main.py
  test_model.py
  train_model.py
dataset/
  predict_dataset.csv
hardware-images/
  Complete edge ai project.jpeg
  Oled Output.png
  ThigSpeak dashboard.png
models/
  edge_ai_model.pkl
logs/                         Created when the application runs
requirements.txt
```

## Project images

### Hardware setup

![Raspberry Pi and sensor hardware setup](<hardware-images/Complete edge ai project.jpeg>)

### OLED output examples

![OLED normal, warning, and fault outputs](<hardware-images/Oled Output.png>)

### ThingSpeak dashboard

![ThingSpeak sensor dashboard](<hardware-images/ThigSpeak dashboard.png>)
