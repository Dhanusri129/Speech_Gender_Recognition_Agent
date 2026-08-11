import joblib
import numpy as np
import csv
import os
from datetime import datetime

from audio_processor import extract_features


# ==========================================
# LOAD TRAINED ML COMPONENTS
# ==========================================

model = joblib.load("mlp_gender_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")


# ==========================================
# LOG FILE
# ==========================================

LOG_FILE = "interaction_logs.csv"


# ==========================================
# SAVE INTERACTION LOG
# ==========================================

def save_log(
    audio_file,
    gender,
    confidence,
    feature_count
):

    file_exists = os.path.exists(
        LOG_FILE
    )

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # Create header only once
        if not file_exists:

            writer.writerow([
                "Timestamp",
                "Audio File",
                "Predicted Gender",
                "Confidence",
                "Features"
            ])

        # Save analysis
        writer.writerow([
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            audio_file,
            gender,
            round(confidence, 2),
            feature_count
        ])


# ==========================================
# ANALYZE VOICE
# ==========================================

def analyze_voice(
    audio_file,
    display_name=None
):

    # --------------------------------------
    # Extract acoustic features
    # --------------------------------------

    features = extract_features(
        audio_file
    )


    # --------------------------------------
    # Reshape features
    # --------------------------------------

    features = features.reshape(
        1, -1
    )


    # --------------------------------------
    # Scale features
    # --------------------------------------

    features_scaled = scaler.transform(
        features
    )


    # --------------------------------------
    # Prediction
    # --------------------------------------

    prediction = model.predict(
        features_scaled
    )[0]


    # --------------------------------------
    # Prediction probabilities
    # --------------------------------------

    probabilities = model.predict_proba(
        features_scaled
    )[0]


    # --------------------------------------
    # Convert prediction to gender
    # --------------------------------------

    gender = encoder.inverse_transform(
        [prediction]
    )[0]


    # --------------------------------------
    # Calculate confidence
    # --------------------------------------

    confidence = float(
        np.max(probabilities) * 100
    )


    # --------------------------------------
    # Display filename
    # --------------------------------------

    filename = (
        display_name
        if display_name
        else audio_file
    )


    # --------------------------------------
    # Save interaction
    # --------------------------------------

    save_log(
        filename,
        gender,
        confidence,
        len(features[0])
    )


    # --------------------------------------
    # Generate analysis report
    # --------------------------------------

    report = {

        "timestamp":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "audio_file":
            filename,

        "gender":
            gender,

        "confidence":
            round(confidence, 2),

        "features":
            len(features[0])
    }


    return report


# ==========================================
# TEST AGENT DIRECTLY
# ==========================================

if __name__ == "__main__":

    result = analyze_voice(
        "audio/test.wav",
        "test.wav"
    )


    print(
        "\n=============================="
    )

    print(
        "     SPEECH ANALYSIS REPORT"
    )

    print(
        "=============================="
    )


    print(
        "Gender      :",
        result["gender"]
    )


    print(
        "Confidence  :",
        result["confidence"],
        "%"
    )


    print(
        "Features    :",
        result["features"]
    )


    print(
        "Audio       :",
        result["audio_file"]
    )


    print(
        "Timestamp   :",
        result["timestamp"]
    )


    print(
        "=============================="
    )


    print(
        "\nInteraction logged successfully! 📝"
    )