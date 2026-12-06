![Fingerspelling — Live letter recognition](./cover.svg)

Hold a single letter steady in front of the camera. The outline shows which hand the tracker picked up. The strip below the video shows the classifier’s best guess.

**Why some letters are harder.** ASL letters such as J and Z depend on movement. This demo sees one frame at a time, so it misses the path a finger traces. It handles individual hand shapes and cannot translate sentences.

## Run locally

Use a virtual environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python 3_app.py
```

Keep your full hand in frame against a plain background. Press **Q** to close the camera.

> The app loads `model.p` with Python pickle. Only load files from a source you trust.

## Explore the pipeline

[Convert examples](1_convert.py) → [Train the classifier](2_train_model.py) → [Run live recognition](3_app.py)

The repository includes `data.pickle` and `model.p`. Back up the model before retraining because the training script writes to the same filename.
