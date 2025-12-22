# Real-Time Sign Language Detector

This project detects American Sign Language (ASL) alphabets in real-time using Python, OpenCV, and MediaPipe.

## How it works
1. **MediaPipe** extracts 21 hand landmarks from the webcam feed.
2. A **Random Forest Classifier** (trained on the Kaggle ASL Alphabet dataset) predicts the character.
3. **OpenCV** displays the result on the screen.

## Setup
1. Install requirements: `pip install -r requirements.txt`
2. Download the [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and extract it to the project folder.
3. Run `1_convert_fast.py` to process the data.
4. Run `2_train.py` to train the model.
5. Run `3_app.py` to start the detector.