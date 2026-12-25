# ADAS Miniature: Traffic-Sign Vision on Jetson Nano + STM32 Central Node

Embedded vision and telemetry chain for a miniature ADAS vehicle (ENSIT, 2026).
A camera feeds a **Jetson Nano** that detects and reads traffic signs. It streams the result over **UART** to the
**STM32F407 central node**, which publishes it over **Wi-Fi/MQTT** (ESP32 in ESP-AT mode) to a **Node-RED** dashboard.
Two STM32 sensor nodes will send their measurements to the central node over **CAN** (see [Roadmap](#roadmap)).

> Educational prototype, not intended for a real vehicle.

```mermaid
flowchart LR
    CAM[Camera<br/>CSI or USB] --> JET[Jetson Nano<br/>detection + CNN<br/>3-of-5 vote]
    JET -- "UART 115200 8N1<br/>SIGN,50,94 every 200 ms" --> STM[STM32F407<br/>central node]
    N1[STM32 node<br/>DS1621 temperature, I2C] -. "CAN (in progress)" .-> STM
    N2[STM32 node<br/>ADC acquisition] -. "CAN (in progress)" .-> STM
    STM -- "USART3 / ESP-AT" --> ESP[ESP32<br/>Wi-Fi]
    ESP -- "MQTT, topic adas/etat" --> BRK[MQTT broker<br/>HiveMQ :1883]
    BRK --> NR[Node-RED<br/>dashboard]
```

## 1. Traffic-sign vision (`JetsonNano/`)

**Pipeline**

1. **Pre-processing.** 5×5 Gaussian blur, HSV conversion and CLAHE to equalise lighting.
2. **Detection.** Red/blue colour masks, morphology, contour shape analysis (circles, triangles, octagons) and the Hough transform. The output is a set of candidate regions.
3. **Classification.** A small CNN trained in PyTorch (CUDA) and exported to **ONNX** (opset 11), run with OpenCV `cv2.dnn`. An alternative template-matching method (Otsu + correlation) is kept with `--modeles`.
4. **Temporal vote.** A sign is validated only if it wins 3 of the last 5 frames, which rejects isolated errors.
5. **UART output.** A line is sent every 200 ms, and `SIGN,NONE,0` also acts as a heartbeat.

**Classes:** 28 signs plus an "other" class. These cover speed limits 20–120, end of limit, STOP, yield, no entry, curves, pedestrians, school, generic danger, mandatory directions, keep left/right and roundabout.

**Training data:** GTSRB, French street-level photos (Panoramax), BelgiumTSC, crops from GTSDB scenes and synthetic signs (`tools/generate_signs.py`).

**Tested on the Jetson Nano** (JetPack 4.6).

**Recognition results** (`JetsonNano/models/rapport_test.txt`, evaluated on the PC test sets):

| Test set | Images | Accuracy |
|---|---|---|
| GTSRB official test set | 12,630 | **99.63 %** |
| French Panoramax photos, never seen in training | 13,917 crops | **98.13 %** |
| GTSRB with confidence threshold 0.80 | 97.47 % accepted | **99.95 %** correct among accepted |

On the development PC, recognition takes **2.6 ms per 320×240 frame** with the template method. Timing on the Jetson Nano is measured with `--log` (columns `reconnaissance_ms`, `fps`).

Confusion matrices: `JetsonNano/models/confusion_test.png`, `JetsonNano/models/confusion_fr.png`.

## 2. STM32 central node (`STM32/ADAS_Jetson_MQTT_BareMetal/`)

The central node runs on an STM32F407 (Discovery board). The current version receives the Jetson results and publishes them over MQTT; reception of the two sensor nodes over CAN is on the [roadmap](#roadmap). It is written at register level with CMSIS only: no HAL and no RTOS.

- **Timing:** SysTick gives a 1 ms time base. A single cooperative `service()` loop keeps both UARTs serviced, even while a Wi-Fi join is in progress.
- **USART2 (Jetson):** the line parser checks the format, label and confidence range, and counts framing and overrun errors.
- **USART3 (ESP32, ESP-AT):** received bytes go into a 512-byte ring buffer. The firmware joins Wi-Fi (`AT+CWJAP`), connects to MQTT (`AT+MQTTUSERCFG`, `AT+MQTTCONN`) and publishes a JSON message about every 500 ms (`AT+MQTTPUBRAW`), with automatic reconnection.
- **Payload:** `{"panneau":"50","confiance":94,"jetson":1,"esp32":1}`.
- **Diagnostic LEDs:**
  - Green: a valid Jetson frame arrived less than 1 s ago.
  - Orange: the last MQTT publish succeeded.
  - Blue: Wi-Fi is connected.
  - Red: blink codes 1–4 for the AT, Wi-Fi, MQTT and publish stages.
- **Dashboard:** `Node-RED/vision_mqtt.json`, viewed at `http://localhost:1880/ui`.

**Wiring**

| Link | STM32 | Other side |
|---|---|---|
| Jetson → STM32 | PA3 (USART2 RX) | Jetson pin 8 (TX), common GND |
| STM32 → ESP32 | PC10 TX / PC11 RX (USART3) | GPIO16 RX / GPIO17 TX, common GND |

## Roadmap

The following parts of the vehicle are still in progress:

- **Two STM32 sensor nodes:** DS1621 temperature sensor over I2C and ADC acquisition.
- **CAN bus:** sending the sensor nodes' data to the central node, which will receive and combine it with the vision results.

## Quick start

**Vision (PC, Windows):**
```cmd
cd JetsonNano
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --cnn
```
To test without a camera, run `python main.py --cnn --image dataset/templates/STOP.png`.

**Vision (Jetson Nano, JetPack 4.6):**
```bash
python3 main.py --csi --cnn --port /dev/ttyTHS1
```

**Central node:**
1. Copy `Core/Inc/wifi_identifiants.example.h` to `wifi_identifiants.h` and fill in your Wi-Fi and broker settings. This file is git-ignored.
2. Open `MDK-ARM/ADAS_Jetson_MQTT.uvprojx` in Keil µVision (Arm Compiler 6, STM32F4xx pack), then build and flash.
3. Start an MQTT broker on port 1883 and import the Node-RED flow.

## Repository layout

```
JetsonNano/   vision pipeline, CNN models, training & evaluation tools, unit tests
STM32/        STM32F407 central node, bare-metal (Keil MDK project) + Node-RED flow
Guide/        detailed documentation (French): installation, image processing, CNN, tests
```

Detailed French documentation: [README_FR.md](README_FR.md), [LISEZMOI_JETSON.md](LISEZMOI_JETSON.md), [Guide/](Guide/00_LISEZMOI.md).

## Tech stack

Python, OpenCV, PyTorch, ONNX, NumPy, pySerial · C (CMSIS, register level), Keil MDK · ESP-AT, MQTT, Node-RED · NVIDIA Jetson Nano, STM32F407
