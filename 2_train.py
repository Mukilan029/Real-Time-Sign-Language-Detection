import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading data...")
try:
    data_dict = pickle.load(open('./data.pickle', 'rb'))
except FileNotFoundError:
    print("Error: data.pickle not found. Run Step 2 first!")
    exit()

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Split data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

print("Training Model... (Please wait)")
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Calculate accuracy
y_pred = model.predict(X_test)
score = accuracy_score(y_test, y_pred)

print(f"---------------------------------")
print(f"Model Accuracy: {score * 100:.2f}%")
print(f"---------------------------------")

with open('model.p', 'wb') as f:
    pickle.dump(model, f)
    
print("Success! Model saved as 'model.p'")