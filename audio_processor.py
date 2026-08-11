import librosa
import numpy as np
from scipy.stats import skew, kurtosis


def extract_features(audio_file):

    # Load audio
    y, sr = librosa.load(audio_file, sr=22050, mono=True)

    # Remove silence
    y, _ = librosa.effects.trim(y)

    # ------------------------------------------------
    # 1. meanfreq
    # ------------------------------------------------
    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr
    )[0]

    meanfreq = np.mean(spectral_centroid)

    # ------------------------------------------------
    # 2. sd
    # ------------------------------------------------
    sd = np.std(spectral_centroid)

    # ------------------------------------------------
    # 3. median
    # ------------------------------------------------
    median = np.median(spectral_centroid)

    # ------------------------------------------------
    # 4 & 5. Q25 and Q75
    # ------------------------------------------------
    Q25 = np.percentile(spectral_centroid, 25)
    Q75 = np.percentile(spectral_centroid, 75)

    # ------------------------------------------------
    # 6. IQR
    # ------------------------------------------------
    IQR = Q75 - Q25

    # ------------------------------------------------
    # 7. skew
    # ------------------------------------------------
    skew_value = skew(spectral_centroid)

    # ------------------------------------------------
    # 8. kurt
    # ------------------------------------------------
    kurt_value = kurtosis(spectral_centroid)

    # ------------------------------------------------
    # 9. spectral entropy
    # ------------------------------------------------
    S = np.abs(librosa.stft(y)) ** 2
    S = S / (np.sum(S, axis=0, keepdims=True) + 1e-10)

    sp_ent = -np.sum(
        S * np.log2(S + 1e-10),
        axis=0
    )

    sp_ent = np.mean(sp_ent)

    # ------------------------------------------------
    # 10. spectral flatness
    # ------------------------------------------------
    sfm = np.mean(
        librosa.feature.spectral_flatness(y=y)
    )

    # ------------------------------------------------
    # 11. mode
    # ------------------------------------------------
    mode = np.mean(
        librosa.feature.spectral_centroid(
            y=y, sr=sr
        )
    )

    # ------------------------------------------------
    # 12. centroid
    # ------------------------------------------------
    centroid = np.mean(
        librosa.feature.spectral_centroid(
            y=y, sr=sr
        )
    )

    # ------------------------------------------------
    # Pitch features
    # ------------------------------------------------

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr
    )

    f0_clean = f0[~np.isnan(f0)]

    if len(f0_clean) > 0:

        meanfun = np.mean(f0_clean)
        minfun = np.min(f0_clean)
        maxfun = np.max(f0_clean)

    else:

        meanfun = 0
        minfun = 0
        maxfun = 0

    # ------------------------------------------------
    # Dominant frequency
    # ------------------------------------------------

    frequencies = np.fft.rfftfreq(
        len(y),
        1 / sr
    )

    spectrum = np.abs(
        np.fft.rfft(y)
    )

    dominant_frequency = frequencies[
        np.argmax(spectrum)
    ]

    meandom = dominant_frequency

    mindom = np.min(frequencies)

    maxdom = np.max(frequencies)

    dfrange = maxdom - mindom

    # ------------------------------------------------
    # Modulation index
    # ------------------------------------------------

    modindx = np.std(y)

    # ------------------------------------------------
    # Create feature vector
    # ------------------------------------------------
    feature_names = [
    "meanfreq",
    "sd",
    "median",
    "Q25",
    "Q75",
    "IQR",
    "skew",
    "kurt",
    "sp.ent",
    "sfm",
    "mode",
    "centroid",
    "meanfun",
    "minfun",
    "maxfun",
    "meandom",
    "mindom",
    "maxdom",
    "dfrange",
    "modindx"
]
    features = np.array([
        meanfreq,
        sd,
        median,
        Q25,
        Q75,
        IQR,
        skew_value,
        kurt_value,
        sp_ent,
        sfm,
        mode,
        centroid,
        meanfun,
        minfun,
        maxfun,
        meandom,
        mindom,
        maxdom,
        dfrange,
        modindx
    ])

    return features


if __name__ == "__main__":

    features = extract_features("audio/test.wav")

    print("\nExtracted Features:")
    print(features)

    print("\nNumber of features:", len(features))
def get_feature_details(audio_file):

    features = extract_features(audio_file)

    feature_names = [
        "Mean Frequency",
        "Standard Deviation",
        "Median Frequency",
        "Q25",
        "Q75",
        "IQR",
        "Skewness",
        "Kurtosis",
        "Spectral Entropy",
        "Spectral Flatness",
        "Mode",
        "Centroid",
        "Mean Pitch",
        "Minimum Pitch",
        "Maximum Pitch",
        "Mean Dominant Frequency",
        "Minimum Dominant Frequency",
        "Maximum Dominant Frequency",
        "Frequency Range",
        "Modulation Index"
    ]

    return dict(zip(feature_names, features))