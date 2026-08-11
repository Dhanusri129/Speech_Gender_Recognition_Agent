import joblib
import numpy as np

from audio_processor import extract_features


# Load trained files
model = joblib.load("mlp_gender_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")


# Extract features from test audio
features = extract_features("audio/test.wav")

print("Number of features:", len(features))


# Convert to 2D array
features = features.reshape(1, -1)


# Scale features
features_scaled = scaler.transform(features)


# Prediction
prediction = model.predict(features_scaled)[0]

# Probability
probability = model.predict_proba(features_scaled)[0]

# Convert 0/1 back to label
label = encoder.inverse_transform([prediction])[0]

confidence = np.max(probability) * 100


print("\n----------------------------")
print("Speech Classification Result")
print("----------------------------")
print("Prediction :", label)
print("Confidence :", round(confidence, 2), "%")