from pathlib import Path

import librosa
import numpy as np


# ============================================================
# Audio configuration
# ============================================================

SAMPLE_RATE = 22050
TARGET_DURATION = 30.0
SEGMENT_DURATION = 5.0

N_MFCC = 20
N_CHROMA = 12

N_FFT = 2048
HOP_LENGTH = 512

NODE_FEATURE_DIM = N_MFCC + N_CHROMA


# ============================================================
# Audio loading
# ============================================================

def load_audio(
    audio_path,
    sr=SAMPLE_RATE,
    target_duration=TARGET_DURATION,
):
    """
    Load mono audio, resample to 22,050 Hz,
    peak-normalize, and pad/trim to exactly 30 seconds.
    """

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    y, _ = librosa.load(
        audio_path,
        sr=sr,
        mono=True
    )

    # Replace invalid values if any
    y = np.nan_to_num(
        y,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Per-track peak normalization
    max_abs = np.max(np.abs(y))

    if max_abs > 0:
        y = y / max_abs

    target_samples = int(
        sr * target_duration
    )

    y = librosa.util.fix_length(
        y,
        size=target_samples
    )

    return y.astype(np.float32)


# ============================================================
# Segmentation
# ============================================================

def split_into_segments(
    y,
    sr=SAMPLE_RATE,
    segment_duration=SEGMENT_DURATION,
):
    """
    Split fixed-length audio into equal 5-second segments.
    """

    segment_samples = int(
        sr * segment_duration
    )

    if len(y) % segment_samples != 0:
        raise ValueError(
            "Audio length is not divisible "
            "by segment length."
        )

    num_segments = (
        len(y) // segment_samples
    )

    segments = []

    for index in range(num_segments):

        start = (
            index * segment_samples
        )

        end = (
            start + segment_samples
        )

        segments.append(
            y[start:end]
        )

    return segments


# ============================================================
# Segment feature extraction
# ============================================================

def extract_segment_features(
    segment,
    sr=SAMPLE_RATE,
):
    """
    Extract one 32-D node feature:

        20 mean MFCC coefficients
        +
        12 mean chroma coefficients
    """

    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    chroma = librosa.feature.chroma_stft(
        y=segment,
        sr=sr,
        n_chroma=N_CHROMA,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    chroma_mean = np.mean(
        chroma,
        axis=1
    )

    features = np.concatenate(
        [
            mfcc_mean,
            chroma_mean,
        ]
    )

    features = np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if features.shape[0] != NODE_FEATURE_DIM:
        raise ValueError(
            f"Expected {NODE_FEATURE_DIM} features, "
            f"got {features.shape[0]}"
        )

    return features.astype(
        np.float32
    )


# ============================================================
# Full-track feature extraction
# ============================================================

def extract_track_node_features(
    audio_path,
):
    """
    Convert one audio clip into a segment-node matrix.

    Expected output for the current configuration:

        shape = (6, 32)
    """

    y = load_audio(
        audio_path
    )

    segments = split_into_segments(
        y
    )

    node_features = np.stack(
        [
            extract_segment_features(
                segment
            )
            for segment in segments
        ],
        axis=0
    )

    return node_features.astype(
        np.float32
    )


# ============================================================
# Simple standalone test
# ============================================================

if __name__ == "__main__":

    print(
        "Sample rate:",
        SAMPLE_RATE
    )

    print(
        "Target duration:",
        TARGET_DURATION
    )

    print(
        "Segment duration:",
        SEGMENT_DURATION
    )

    print(
        "Node feature dimension:",
        NODE_FEATURE_DIM
    )
