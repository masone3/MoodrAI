import librosa
import numpy as np


def extract_harmony_features(audio_path):
    y, sr = librosa.load(audio_path, duration=30)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    chroma_sum = float(np.sum(chroma))
    chroma_max = float(np.max(chroma))

    tone_strength = librosa.feature.tone_strength(y=y, sr=sr)
    tone_mean = float(np.mean(tone_strength))

    return {
        "harmony_sum": chroma_sum,
        "harmony_max": chroma_max,
        "tone_mean": tone_mean,
    }
