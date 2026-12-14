# Task 3 — AI Hand Gesture Recognition

A real-time webcam demo that detects one hand with MediaPipe Hands, classifies four basic gestures, and displays the result over the camera feed.

## Recognized gestures

| Gesture | Rule used |
|---|---|
| Open Hand | Four fingers and thumb extended |
| Fist | Four fingers and thumb folded |
| Thumbs Up | Thumb extended while four fingers are folded |
| Victory / Peace | Index and middle fingers extended; ring and little fingers folded |

## Run it

Use Python 3.10 or 3.11. From this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python gesture_app.py
```

If your webcam is not device 0, run `python gesture_app.py --camera 1`. Add `--mirror` for a selfie-style preview. Press **Q** or **Esc** to close the window. Give the app permission to access the camera if prompted.

## How it works

1. OpenCV captures each webcam frame and converts it to RGB.
2. MediaPipe Hand Landmarker finds hand landmarks and estimates handedness. On first run, the official model file downloads automatically into this project folder.
3. Simple landmark geometry checks whether each fingertip is extended relative to its joint. Gesture rules map those states to the four supported labels.
4. A seven-frame majority vote smooths brief classification changes. OpenCV draws the landmark skeleton, label, and approximate frame rate.

This is a lightweight rule-based vision demo; it does not train a custom neural network. The rules work best with one upright hand, a visible palm, steady lighting, and a plain background. Sideways hands and unusual camera angles may be labeled “No supported gesture.”

## Project files

- `gesture_app.py` — webcam application and gesture rules
- `requirements.txt` — Python dependencies
- `screenshots/` — place a real screenshot of the running demo here before portal submission
- `demo/` — place a short recording of the running demo here before portal submission

## Evidence for submission

Run the app and capture a screenshot showing the camera window and detected gesture. Record a short demo showing Open Hand, Fist, Thumbs Up, and Victory / Peace. Only include genuine captures from a working webcam run; this project package does not fabricate screenshots or a demo recording.

## Troubleshooting

- **Camera does not open:** close other apps using it, check operating-system camera permissions, or try `--camera 1`.
- **Poor recognition:** keep the palm facing the camera, show the whole hand, and use even lighting.
- **Dependency installation fails:** use Python 3.10 or 3.11 in a clean virtual environment, then retry the install command.
