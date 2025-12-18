# Real-Time Attention Monitoring System

A real-time, vision-based attention monitoring system built using **Python, MediaPipe, and OpenCV**.  
The system analyzes facial landmarks, head pose, and eye alignment to estimate user attention in a **privacy-first, explainable, and noise-robust** manner.

---

## 🔍 Overview

This project demonstrates how real-time computer vision systems can be designed to:
- Handle noisy signals
- Avoid frame-rate bias
- Reduce false positives
- Respect user privacy

Instead of reacting to raw frame-level signals, the system uses **temporal reasoning, smoothing, and state-based logic** to model human attention more realistically.

---

## ✨ Key Features

- **Real-time face landmark detection** using MediaPipe Face Mesh  
- **Head pose estimation** (yaw & pitch) with geometric modeling  
- **Eye-alignment grace logic** to prevent false “look-away” detection  
- **Temporal smoothing & dead zones** to suppress jitter  
- **State-based attention scoring** with cooldowns (not frame-based penalties)  
- **Visual explainability** with on-screen tracking lines and status indicators  
- **Privacy-first design** (no video, images, or audio stored)

---

## 🧠 How Attention Is Modeled

The system fuses multiple weak signals instead of relying on a single cue:

- Head pose deviation (yaw / pitch)
- Eye alignment relative to face center
- Blink detection
- Multi-face presence

### Temporal Logic
- Head pose deviation must persist for **≥ 3 seconds** before affecting the score
- Penalties are **rate-limited** to avoid runaway decay
- Brief movements and natural blinks are ignored

This avoids common pitfalls in real-time vision systems.

---

## 🔐 Privacy Considerations

- No audio capture
- No video or image storage
- All processing is done **locally on-device**
- Only anonymized event metadata (timestamps + reason) is logged

This design intentionally avoids invasive data collection.

---

## 🧪 Testing & Validation

The system was manually tested under:
- Different lighting conditions
- Webcam jitter
- Brief head movements
- Sustained attention loss
- Multiple faces entering the frame

Visual overlays were added to validate pose estimation and scoring behavior in real time.

---

## 📁 Project Structure

```text
attention-monitor/
├── main.py
├── requirements.txt
├── vision/
│ ├── face_mesh.py
│ ├── head_pose.py
│ └── gaze.py
├── scoring/
│ └── attention_score.py
├── utils/
│ └── timer.py
└── logs/
└── events.json
```


---

## 🚀 Getting Started

### Requirements
- Python 3.10 or 3.11 (recommended for MediaPipe stability)

### Installation
```bash
pip install -r requirements.txt
```
### Run
```bash
python main.py
```
Press ESC to exit.

## Output

- Real-time attention score displayed on screen  
- Status indicators explaining current system decisions  
- Event metadata logged to `logs/events.json`

---

## Environment Notes

MediaPipe relies on native extensions that are not yet stable on Python 3.12+.  
This project intentionally targets **Python 3.10–3.11** for reliability on Windows.

---

## Future Improvements (Optional)

- Short calibration phase per user  
- Adaptive thresholds based on baseline posture  
- Aggregated session analytics  
- Cross-platform packaging  

---

## Disclaimer

This project is intended for **educational and research purposes only**.  
It does not attempt to determine intent or behavior, and should not be used as a standalone decision-making system.


