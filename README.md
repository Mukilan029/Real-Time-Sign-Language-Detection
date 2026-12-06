![Fingerspelling — Live letter recognition](./cover.svg)

**[Camera app](3_app.py) · [Classifier](2_train_model.py) · [Local setup](#run-locally)**

---

A webcam demo for individual ASL hand shapes. MediaPipe locates one hand, then a classifier estimates a letter from its landmarks. The app processes one frame at a time, so it cannot translate sentences or reliably capture letters that depend on motion.

## Run locally

Use a virtual environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python 3_app.py
```

Keep your full hand in frame against a plain background. The outline shows the detected hand and the label shows the predicted character. Press **Q** to close the camera.

> The app loads `model.p` with Python pickle. Only load files from a source you trust.

## Explore the pipeline

[Convert examples](1_convert.py) → [Train the classifier](2_train_model.py) → [Run live recognition](3_app.py)

The repository includes `data.pickle` and `model.p`. Back up the model before retraining because the training script writes to the same filename.
