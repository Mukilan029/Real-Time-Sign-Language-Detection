from pathlib import Path
import pickle

import cv2
import numpy as np


MODEL_PATH = Path(__file__).with_name("model.p")


def predict_letter(model, landmarks):
    # Keep the x, y order used by 1_convert.py.
    points = np.array([(p.x, p.y) for p in landmarks], dtype=np.float32)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None
    letter = model.predict(points.reshape(1, 42))[0]
    return str(letter), points


def render(frame, prediction):
    height, width = frame.shape[:2]
    label = "Show one hand"
    if prediction is not None:
        letter, points = prediction
        size = np.array([width, height])
        start = np.clip(points.min(axis=0) * size - 10, 0, size - 1).astype(int)
        end = np.clip(points.max(axis=0) * size + 10, 0, size - 1).astype(int)
        cv2.rectangle(frame, tuple(start), tuple(end), (109, 228, 239), 2)
        label = f"Letter   /   {letter}"

    bar = np.full((62, width, 3), (53, 38, 26), dtype=np.uint8)
    cv2.putText(bar, label, (16, 39), 0, min(.7, width / 760), (132, 233, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, "Q  EXIT", (width - 80, 37), 0, .46, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack((frame, bar))


def run_camera(model, mp):
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open camera 0. Check camera access and close other video apps.")
        hands = mp.solutions.hands
        styles = mp.solutions.drawing_styles
        with hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("The camera stopped sending frames.")
                frame = cv2.flip(frame, 1)
                result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                prediction = None
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand, hands.HAND_CONNECTIONS,
                        styles.get_default_hand_landmarks_style(),
                        styles.get_default_hand_connections_style(),
                    )
                    prediction = predict_letter(model, hand.landmark)
                cv2.imshow("Fingerspelling | Live letters", render(frame, prediction))
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    import mediapipe as mp

    if not MODEL_PATH.is_file():
        raise SystemExit("Missing model.p. Run python 2_train.py from the project folder first.")
    if not hasattr(mp, "solutions"):
        raise SystemExit("This demo needs MediaPipe Hands. Install the version in requirements.txt.")
    # Pickle can run code. Only use a model from a trusted source.
    with MODEL_PATH.open("rb") as source:
        model = pickle.load(source)
    if getattr(model, "n_features_in_", 42) != 42:
        raise SystemExit("This model expects different features. Retrain with 2_train.py.")
    try:
        run_camera(model, mp)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
