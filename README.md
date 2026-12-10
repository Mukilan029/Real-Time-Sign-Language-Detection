![Fingerspelling — Live letter recognition](./cover.svg)

Hold a single letter steady in front of the camera. The outline shows which hand the tracker picked up. The strip below the video shows the classifier’s best guess.

**Why some letters are harder.** ASL letters such as J and Z depend on movement. This demo sees one frame at a time, so it misses the path a finger traces. It handles individual hand shapes and cannot translate sentences.

## Run locally

Use a Python 3.11 virtual environment and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python 3_app.py
```

Keep your full hand in frame against a plain background. Press **Q** to close the camera.

> The app loads `model.p` with Python pickle. Only load files from a source you trust.

Run `python -m unittest test_letters` to check landmark handling and camera cleanup without opening a webcam.

## Explore the pipeline

[Convert examples](1_convert.py) → [Train the classifier](2_train.py) → [Run live recognition](3_app.py)

The repository includes `data.pickle` and `model.p`. For retraining, point `DATA_DIR` in `1_convert.py` to your labelled images or use a trusted `data.pickle`. Back up `model.p` before running `python 2_train.py`. The separate `2_train_model.py` script expects a CSV instead.
