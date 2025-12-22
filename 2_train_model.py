import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading data...")
# Load the data you collected
data = pd.read_csv('hand_data.csv')

# Separate the coordinates (X) from the labels (y)
X = data.drop('label', axis=1)
y = data['label']

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training the model... (This might take a few seconds)")
# Initialize the AI model (Random Forest)
model = RandomForestClassifier()

# Train the model
model.fit(X_train, y_train)

# Test the accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"--------------------------------")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print(f"--------------------------------")

# Save the trained model to a file
with open('model.p', 'wb') as f:
    pickle.dump(model, f)

print("Success! Model saved as 'model.p'")