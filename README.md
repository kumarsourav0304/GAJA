# 🐘 GAJA – GajaAlert
### AI-Powered Elephant Detection and Early Warning System

GAJA (GajaAlert) is an intelligent wildlife monitoring and alert system designed to reduce human-elephant conflicts. It uses sensors, computer vision, and GPS-based location tracking to detect elephant movement and generate timely alerts.

The project combines hardware components with AI-powered detection to support early warning and improve safety for people living near elephant movement zones.

---

## 🎯 Problem Statement

Human-elephant conflicts are a serious concern in areas where human settlements and elephant habitats overlap. Unexpected elephant movement near villages, farms, and roads can result in property damage, crop destruction, injuries, and loss of life.

Traditional monitoring methods often depend on manual observation, which can delay warnings.

GAJA aims to provide an automated monitoring and early warning solution.

## 💡 Proposed Solution

GAJA uses a combination of sensors and AI-based computer vision.

1. **Motion Detection:** PIR and ultrasonic sensors help identify movement or nearby objects.
2. **Camera Activation:** The camera is activated when the sensor-based detection conditions are met.
3. **AI Detection:** A YOLO-based computer vision model analyzes camera frames to identify elephants.
4. **Location Tracking:** GPS provides geographical coordinates of the detected event.
5. **Alert Generation:** The system can generate alerts through its notification module.
6. **Monitoring Dashboard:** A Python-based dashboard provides a visual interface for monitoring the system.

## ⚙️ Technologies Used

### Hardware
- Arduino Board
- PIR Motion Sensor
- Ultrasonic Sensor
- GPS Module
- Camera Module
- Servo Motor
- Buzzer
- LEDs
- Jumper Wires
- Resistors

### Software
- Python
- YOLO11 (YOLO-based object detection)
- OpenCV / Computer Vision
- Arduino IDE
- HTML
- Git and GitHub

### AI / Machine Learning
- YOLO11 Large model (`yolo11l.pt`)
- Real-time object detection
- Image and video frame processing

## 🔄 System Workflow

1. Sensors continuously monitor the surrounding area.
2. When the configured detection conditions are satisfied, the camera monitoring process is activated.
3. Camera frames are processed by the Python application.
4. The YOLO model analyzes the frames for elephant detection.
5. When an elephant is detected, the event management module handles the detection event.
6. GPS coordinates can be used to identify the event location.
7. The notification system can generate alerts.
8. The dashboard provides a monitoring interface.

## 📁 Project Structure

```text
GAJA/
│
├── arduino/
│   └── GajaAlert_PIR/
│       └── GajaAlert_PIR.ino
│
├── config/
│   └── settings.json
│
├── output/
│
├── python/
│   ├── camera_stream.py
│   ├── dashboard.py
│   ├── elephant_detector.py
│   ├── event_manager.py
│   ├── frame_preprocessor.py
│   ├── main.py
│   ├── serial_reader.py
│   ├── sms_notifier.py
│   │
│   └── templates/
│       └── dashboard.html
│
├── yolo11l.pt
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/kumarsourav0304/GAJA.git
```

### 2. Open the Project

```bash
cd GAJA
```

Open the folder in Visual Studio Code.

### 3. Create a Python Virtual Environment

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

Install the Python packages required by the project. The dependency list should be maintained in a `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 5. Configure the System

Check the configuration file:

```text
config/settings.json
```

Update the required hardware, camera, serial communication, GPS, and notification settings according to your setup.

Do not share API keys, passwords, or private credentials in the repository.

### 6. Upload Arduino Code

1. Open Arduino IDE.
2. Open `arduino/GajaAlert_PIR/GajaAlert_PIR.ino`.
3. Connect the Arduino board.
4. Select the appropriate board and port.
5. Upload the program.

### 7. Run the Python Application

The main application entry point is:

```bash
python python/main.py
```

Ensure the required hardware and software dependencies are configured before running the application.

## 🌍 Real-World Applications

- Early warning systems near elephant habitats.
- Wildlife monitoring in forest-bordering villages.
- Reducing human-elephant encounters.
- Monitoring elephant movement near agricultural areas.
- Supporting wildlife conservation initiatives.

## 🔮 Future Development

- Improve elephant detection accuracy.
- Integrate more advanced AI models.
- Improve GPS-based tracking and event mapping.
- Develop mobile-based alert notifications.
- Expand monitoring to multiple locations.
- Improve the dashboard with real-time monitoring and event history.
- Optimize power consumption for long-term outdoor deployment.

## 👥 Project Information

**Project Name:** GAJA – GajaAlert

**Project Category:** Artificial Intelligence, Machine Learning, IoT and Wildlife Conservation

**GitHub Repository:**  
https://github.com/kumarsourav0304/GAJA

---

### Our Vision

To use artificial intelligence and IoT technology to create a smarter, safer environment where humans and wildlife can coexist.