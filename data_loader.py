import os
import pandas as pd


def load_deam_annotations(file1):
    df = pd.read_csv(file1, sep=",")
    return df


def get_audio_files(audio_dir, annotations_df):
    audio_map = []
    for _, row in annotations_df.iterrows():
        track_id = row["song_id"]
        valence = row["valence_mean"]
        arousal = row["arousal_mean"]

        audio_path = os.path.join(audio_dir, f"{track_id}.mp3")
        if os.path.exists(audio_path):
            audio_map.append((audio_path, (valence, arousal)))
    return audio_map


def add_binary_labels(df: pd.DataFrame, valence_col="valence_mean", arousal_col="arousal_mean") -> pd.DataFrame:
    valence_threshold = df[valence_col].median()
    arousal_threshold = df[arousal_col].median()

    df["valence_label"] = (df[valence_col] >= valence_threshold).astype(int)
    df["arousal_label"] = (df[arousal_col] >= arousal_threshold).astype(int)

    return df
