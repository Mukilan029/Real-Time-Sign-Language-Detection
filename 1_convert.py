import os
import mediapipe as mp # Move this UP
import cv2             # Move this DOWN
import pickle
import numpy as np

# --- SETTINGS ---
# CHANGE THIS LINE:
# UPDATE THIS LINE:
DATA_DIR = r"D:\SignLanguageProject\asl_alphabet_train\asl_alphabet_train"
LIMIT_PER_CLASS = 2000  # Process 1000 images per letter (Fast & Accurate)

# --- SETUP ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

data = []
labels = []

# Verify dataset exists
if not os.path.exists(DATA_DIR):
    print(f"CRITICAL ERROR: Folder not found: {DATA_DIR}")
    print("Check your folder structure in D: drive!")
    exit()

classes = os.listdir(DATA_DIR)
print(f"Found {len(classes)} classes. Starting processing...")

for category in classes:
    path = os.path.join(DATA_DIR, category)
    if not os.path.isdir(path): continue
        
    print(f"Processing: {category}...")
    
    img_names = os.listdir(path)
    
    # Process only the first 'LIMIT_PER_CLASS' images
    for idx, img_name in enumerate(img_names[:LIMIT_PER_CLASS]):
        img_path = os.path.join(path, img_name)
        img = cv2.imread(img_path)
        
        if img is None: continue

        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get x,y coordinates
                data_aux = []
                for lm in hand_landmarks.landmark:
                    data_aux.extend([lm.x, lm.y])
                
                data.append(data_aux)
                labels.append(category)

print("--------------------------------------------------")
print(f"Success! Processed {len(data)} total samples.")
print("Saving data to 'data.pickle'...")

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("DONE. You can now run Step 3.")