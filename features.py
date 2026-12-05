import os
import librosa
import numpy as np
import matplotlib.pyplot as plt


def extract_features(audio_path, n_mfcc=20) -> dict:
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    y, sr = librosa.load(audio_path, duration=30)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    chroma_mean = np.mean(chroma, axis=1)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2048)
    centroid_mean = np.mean(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=2048)
    bandwidth_mean = np.mean(bandwidth)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=2048)
    contrast_mean = np.mean(contrast, axis=1)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=2048)
    rolloff_mean = np.mean(rolloff)

    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=2048, hop_length=512)
    zcr_mean = np.mean(zcr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    features = {}
    for i, val in enumerate(mfcc_mean):
        features[f"mfcc_{i}"] = float(val)
    for i, val in enumerate(chroma_mean):
        features[f"chroma_{i}"] = float(val)
    for i, val in enumerate(contrast_mean):
        features[f"contrast_{i}"] = float(val)
    features["centroid"] = float(centroid_mean)
    features["bandwidth"] = float(bandwidth_mean)
    features["rolloff"] = float(rolloff_mean)
    features["zcr"] = float(zcr_mean)
    features["tempo"] = float(np.squeeze(tempo))

    return features


def extract_mel_spectrogram(path, sr=22050, n_mels=128, duration: float = 30.0):
    y, sr = librosa.load(path, sr=sr, duration=duration)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def save_spectrogram_image(S_dB, output_path):
    plt.figure(figsize=(3, 3))
    librosa.display.specshow(S_dB, sr=22050, x_axis=None, y_axis=None)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()
