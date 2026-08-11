import streamlit as st
import tempfile
import os
import numpy as np
import pandas as pd

import librosa
import librosa.display
import matplotlib.pyplot as plt

from agent import analyze_voice
from audio_processor import get_feature_details


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Speech Gender Recognition Agent",
    page_icon="🎤",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("🎤 Speech-Based Gender Recognition Agent")

st.write(
    "An AI-powered voice analysis system using "
    "acoustic features and an MLP classifier."
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("⚙️ Controls")

st.sidebar.write(
    "Upload a clear WAV voice recording "
    "for analysis."
)


# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "🎵 Upload a WAV voice recording",
    type=["wav"]
)


# ==========================================
# MAIN APPLICATION
# ==========================================

if uploaded_file is not None:

    # --------------------------------------
    # Save uploaded audio temporarily
    # --------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as temp_file:

        temp_file.write(
            uploaded_file.getbuffer()
        )

        temp_path = temp_file.name


    # --------------------------------------
    # Audio Player
    # --------------------------------------

    st.subheader("🎧 Voice Recording")

    st.audio(
        uploaded_file,
        format="audio/wav"
    )


    # --------------------------------------
    # Load Audio
    # --------------------------------------

    y, sr = librosa.load(
        temp_path,
        sr=22050,
        mono=True
    )


    # ======================================
    # WAVEFORM + SPECTROGRAM
    # ======================================

    st.subheader("📊 Voice Visualization")

    col1, col2 = st.columns(2)


    # --------------------------------------
    # Waveform
    # --------------------------------------

    with col1:

        st.markdown("### 🌊 Waveform")

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        librosa.display.waveshow(
            y,
            sr=sr,
            ax=ax
        )

        ax.set_xlabel(
            "Time (seconds)"
        )

        ax.set_ylabel(
            "Amplitude"
        )

        ax.set_title(
            "Speech Waveform"
        )

        st.pyplot(fig)

        plt.close(fig)


    # --------------------------------------
    # Spectrogram
    # --------------------------------------

    with col2:

        st.markdown("### 🔊 Spectrogram")

        D = librosa.amplitude_to_db(
            np.abs(librosa.stft(y)),
            ref=np.max
        )

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        librosa.display.specshow(
            D,
            sr=sr,
            x_axis="time",
            y_axis="hz",
            ax=ax
        )

        ax.set_title(
            "Speech Spectrogram"
        )

        st.pyplot(fig)

        plt.close(fig)


    # ======================================
    # ANALYZE BUTTON
    # ======================================

    if st.button(
        "🔍 Analyze Voice",
        type="primary"
    ):

        try:

            # --------------------------------
            # Run AI Agent
            # --------------------------------

            result = analyze_voice(
              temp_path,
              uploaded_file.name
            )
            


            st.success(
                "✅ Voice analysis completed!"
            )


            # ==================================
            # AI RESULT
            # ==================================

            st.subheader(
                "🤖 AI Agent Result"
            )

            col1, col2, col3 = st.columns(3)


            with col1:

                st.metric(
                    "Predicted Gender",
                    result["gender"]
                )


            with col2:

                st.metric(
                    "Model Confidence",
                    f'{result["confidence"]}%'
                )


            with col3:

                st.metric(
                    "Features Extracted",
                    result["features"]
                )


            # ==================================
            # ANALYSIS REPORT
            # ==================================

            st.subheader(
                "📋 Analysis Report"
            )

            st.write(
                f"**Audio File:** "
                f"{uploaded_file.name}"
            )

            st.write(
                f"**Prediction:** "
                f"{result['gender']}"
            )

            st.write(
                f"**Model Confidence:** "
                f"{result['confidence']}%"
            )

            st.write(
                f"**Features Used:** "
                f"{result['features']}"
            )

            st.write(
                f"**Analysis Time:** "
                f"{result['timestamp']}"
            )


            # ==================================
            # ACOUSTIC FEATURES
            # ==================================

            st.subheader(
                "🎵 Acoustic Feature Analysis"
            )

            feature_details = get_feature_details(
                temp_path
            )


            # Convert dictionary to DataFrame

            feature_df = pd.DataFrame(
                list(feature_details.items()),
                columns=[
                    "Feature",
                    "Value"
                ]
            )


            feature_df["Value"] = (
                feature_df["Value"].round(4)
            )


            # Display table

            st.dataframe(
                feature_df,
                use_container_width=True,
                hide_index=True
            )


            # ==================================
            # AGENT INSIGHT
            # ==================================

            st.subheader(
                "🤖 Agent Insight"
            )

            st.info(
                f"The trained MLP model classified "
                f"this recording as **{result['gender']}** "
                f"with a model confidence of "
                f"**{result['confidence']}%**. "
                f"The prediction was generated using "
                f"{result['features']} acoustic speech "
                f"features."
            )


        except Exception as e:

            st.error(
                f"❌ Analysis failed: {e}"
            )


        finally:

            # --------------------------------
            # Delete temporary file
            # --------------------------------

            if os.path.exists(temp_path):

                os.remove(temp_path)


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Speech-Based Gender Recognition Agent | "
    "MLP Acoustic Speech Classification"
)
# ==========================================
# ANALYSIS HISTORY
# ==========================================

st.subheader("📜 Analysis History")

if os.path.exists("interaction_logs.csv"):

    history_df = pd.read_csv(
        "interaction_logs.csv"
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No previous analysis records found."
    )