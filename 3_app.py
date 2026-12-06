import cv2
import mediapipe as mp
import pickle
import numpy as np

# Load the trained model
try:
    with open('model.p', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: model.p not found. Run Step 3 first!")
    exit()

# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

print("Camera starting... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Prepare frame
    frame = cv2.flip(frame, 1) # Mirror
    label = "Show one hand"
    H, W, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(rgb_frame)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw Skeleton
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            # Get Data
            data_aux = []
            x_ = []
            y_ = []

            for lm in hand_landmarks.landmark:
                data_aux.extend([lm.x, lm.y])
                x_.append(lm.x)
                y_.append(lm.y)
            
            # Predict
            try:
                prediction = model.predict([np.array(data_aux)])
                predicted_character = prediction[0]
                
                # Draw Box
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) + 10
                y2 = int(max(y_) * H) + 10

                label = "Letter   /   " + str(predicted_character)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (109, 228, 239), 2)
            except (ValueError, IndexError):
                label = "Move your hand into view"

    bar = np.full((62, W, 3), (53, 38, 26), dtype=np.uint8)
    cv2.putText(bar, label, (16, 39), 0, min(.7, W/760), (132, 233, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, "Q  EXIT", (W-80, 37), 0, .46, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow('Fingerspelling | Live letters', np.vstack((frame, bar)))
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
