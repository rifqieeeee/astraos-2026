# ASTRA OS

## Assessment Tool for Rapid Ophthalmic Screening

ASTRA OS is a Raspberry Pi-based offline cataract pre-screening system powered by Edge AI technology. The project combines embedded systems, computer vision, and TensorFlow Keras inference to provide real-time cataract screening using a lightweight AI model running directly on SBC hardware.

The system is designed to support accessible and portable eye health screening, especially in low-resource and connectivity-limited environments.

---

# Project Documentation
https://www.hackster.io/rifqiabdillah/astra-os-assessment-tool-for-rapid-ophthalmic-screening-b0d4e5

---

# Features


* Offline AI Inference
* Real-Time Cataract Screening
* Raspberry Pi Deployment
* Flask-Based Web Interface
* OpenCV Eye Detection
* Lightweight CNN Model
* Portable & Affordable Design
* Desktop Browser Accessibility

---

# System Overview

ASTRA OS uses a camera module connected to a Raspberry Pi to capture eye images in real time. The captured image is processed locally using a TensorFlow Keras CNN model trained for cataract classification.

The system provides:

* Live camera monitoring
* Eye detection
* Image capture
* Cataract prediction
* Confidence score display

All processing runs locally without requiring internet connectivity.

---

# Technologies Used

* Python
* Flask
* OpenCV
* TensorFlow Keras
* Raspberry Pi
* HTML/CSS
* Bootstrap

---

# Project Structure

```text
astra/
│
├── static/
│   ├── asset/
│   └── captures/
│
├── templates/
│   ├── index.html
│   ├── live.html
│   └── result.html
│
├── app.py
├── cataract_detection_model.h5
└── test.py
```

---

# Installation

## 1. Clone Repository

```bash
git clone <repository-url>
cd astra
```

---

## 2. Install Dependencies

```bash
pip install flask
pip install opencv-python
pip install tensorflow
pip install numpy
```

Or install using:

```bash
pip install -r requirements.txt
```

---

# Running the Application

Run the Flask application:

```bash
python app.py
```

Then open:

```text
http://<raspberry-pi-ip>:5000
```

on a desktop browser connected to the same local network.

---

# Workflow

```text
Camera Module
      ↓
OpenCV Streaming
      ↓
Face & Eye Detection
      ↓
Image Preprocessing
      ↓
TensorFlow Keras Inference
      ↓
Prediction Result
      ↓
Flask Web Interface
```

---

# Model Information

The cataract classification model was developed using TensorFlow Keras with a lightweight CNN architecture optimized for Raspberry Pi deployment.

Input Size:

* 150 × 150 pixels

Classes:

* Cataract
* Normal

---

# Demo

Online Demo Interface:

[https://astraos-demo-2026.vercel.app/](https://astraos-demo-2026.vercel.app/)

Note:
The online demo is intended only for interface demonstration purposes. The actual ASTRA OS system is designed to operate locally on Raspberry Pi hardware using offline AI inference.

---

# Hardware

* Raspberry Pi
* USB Camera / Camera Module
* Raspberry Pi Enclosure
* Custom Camera Holder


---

# License

This project was developed for research, educational, and prototype demonstration purposes.

---

# Author

Rifqi Abdillah
