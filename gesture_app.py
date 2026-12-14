"""Real-time webcam hand gesture recognition using MediaPipe Hands."""

from collections import Counter, deque
import argparse
from pathlib import Path
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


GESTURES = {
    "OPEN_HAND": "Open Hand",
    "FIST": "Fist",
    "THUMBS_UP": "Thumbs Up",
    "PEACE": "Victory / Peace",
    "UNKNOWN": "No supported gesture",
}
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
               (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20),
               (0, 17))


def classify_hand(landmarks, handedness):
    """Classify a single hand from normalized MediaPipe landmark coordinates."""
    # Finger tips are above their PIP joints when extended in the usual upright pose.
    lm = landmarks
    extended = [lm[tip].y < lm[pip].y - 0.015
                for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]

    # Thumb points outward from the palm. Handedness lets us use the correct x direction.
    is_right = handedness == "Right"
    thumb_extended = (lm[4].x < lm[3].x - 0.025) if is_right else (lm[4].x > lm[3].x + 0.025)

    index, middle, ring, pinky = extended
    if all(extended) and thumb_extended:
        return "OPEN_HAND"
    if not any(extended) and not thumb_extended:
        return "FIST"
    if thumb_extended and not any(extended):
        return "THUMBS_UP"
    if index and middle and not ring and not pinky:
        return "PEACE"
    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser(description="Recognize four hand gestures from a webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview like a selfie camera")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Try --camera 1 or check camera permissions.")

    if not MODEL_PATH.exists():
        print("Downloading the official MediaPipe hand landmark model (first run only)...")
        urlretrieve(MODEL_URL, MODEL_PATH)
    history = deque(maxlen=7)
    prev_time = time.time()
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    with vision.HandLandmarker.create_from_options(options) as hand_landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = hand_landmarker.detect(mp_image)

            label = "Show one hand"
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                handedness = result.handedness[0][0].category_name
                history.append(classify_hand(hand, handedness))
                current = Counter(history).most_common(1)[0][0]
                label = GESTURES[current]
                height, width = frame.shape[:2]
                points = [(int(p.x * width), int(p.y * height)) for p in hand]
                for start, end in CONNECTIONS:
                    cv2.line(frame, points[start], points[end], (80, 210, 120), 2)
                for point in points:
                    cv2.circle(frame, point, 4, (255, 210, 70), -1)
            else:
                history.clear()

            now = time.time()
            fps = 1 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.rectangle(frame, (12, 12), (410, 94), (18, 24, 34), -1)
            cv2.putText(frame, f"Gesture: {label}", (25, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 220, 120), 2, cv2.LINE_AA)
            cv2.putText(frame, f"FPS: {fps:.1f}  |  Q: quit", (25, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.imshow("Task 3 - Hand Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
