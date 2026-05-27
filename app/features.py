# import librosa
# import numpy as np

# SAMPLE_RATE = 22050
# FRAME_DURATION = 1.0   # seconds per analysis window
# SILENCE_THRESHOLD = 0.0001



# def extract_features(audio_path, frame_duration=FRAME_DURATION):
#     y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

#     frame_samples = int(frame_duration * sr)
#     hop = frame_samples  # non-overlapping 1-second frames

#     # Change this at the top of the file
#     N_FFT = 2048  # standard size, works for any clip length

#     # Then in extract_features, replace ALL occurrences of n_fft=frame_samples with n_fft=N_FFT
#     mfccs    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, hop_length=hop, n_fft=N_FFT)
#     chroma   = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop, n_fft=N_FFT)
#     contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop, n_fft=N_FFT, n_bands=6)
#     centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop, n_fft=N_FFT)
#     rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop, n_fft=N_FFT)
#     zcr      = librosa.feature.zero_crossing_rate(y=y, hop_length=hop, frame_length=N_FFT)

#     # Each is shape (n_features, n_frames) — transpose to (n_frames, n_features)
#     n_frames = mfccs.shape[1]

#     features   = []
#     timestamps = []

#     for i in range(n_frames):
#         frame_audio = y[i*hop : i*hop + frame_samples]
#         if len(frame_audio) < frame_samples:
#             continue
#         if np.max(np.abs(frame_audio)) < SILENCE_THRESHOLD:
#             continue

#         fv = np.concatenate([
#             mfccs[:, i],              # 40 mean values
#             np.std(mfccs[:, max(0,i-1):i+2], axis=1),  # 40 std (local window)
#             chroma[:, i],             # 12
#             contrast[:, i],           # 7
#             [centroid[0, i], rolloff[0, i], zcr[0, i]]  # 3
#         ])  # total 102

#         features.append(fv)
#         timestamps.append({'start': round(i * frame_duration, 2),
#                            'end':   round((i+1) * frame_duration, 2)})

#     features_arr = np.array(features) if features else np.array([])

#     if len(features_arr) < 3:
#         return np.array([]), []  # too short for temporal context, skip entirely
#     features_arr = add_temporal_context(features_arr, window=3)

#     return features_arr, timestamps

# def add_temporal_context(features, window=3):
#     """
#     Stack neighbouring frames together.
#     Frame i becomes: [frame i-1 | frame i | frame i+1]
#     Gives the model temporal context — what came before and after.
#     """
#     pad = window // 2
#     # Pad edges by repeating first/last frame
#     padded = np.pad(features, ((pad, pad), (0, 0)), mode='edge')
    
#     stacked = []
#     for i in range(len(features)):
#         window_frames = padded[i : i + window]       # shape: (window, n_features)
#         stacked.append(window_frames.flatten())       # shape: (window * n_features,)
    
#     return np.array(stacked)

# def _extract_frame_features(frame, sr):
#     # --- existing features ---
#     mfccs    = librosa.feature.mfcc(y=frame, sr=sr, n_mfcc=40)
#     mfcc_mean = np.mean(mfccs, axis=1)
#     mfcc_std  = np.std(mfccs, axis=1)
#     chroma    = librosa.feature.chroma_stft(y=frame, sr=sr)
#     chroma_mean = np.mean(chroma, axis=1)
#     contrast  = librosa.feature.spectral_contrast(y=frame, sr=sr, n_bands=6)
#     contrast_mean = np.mean(contrast, axis=1)
#     spec_centroid = np.mean(librosa.feature.spectral_centroid(y=frame, sr=sr))
#     spec_rolloff  = np.mean(librosa.feature.spectral_rolloff(y=frame, sr=sr))
#     zero_cross    = np.mean(librosa.feature.zero_crossing_rate(frame))

#     # --- NEW: envelope features that distinguish piano from saxophone ---
    
#     # RMS energy over time — captures attack/decay shape
#     rms = librosa.feature.rms(y=frame)[0]
#     rms_mean   = np.mean(rms)
#     rms_std    = np.std(rms)
#     rms_max    = np.max(rms)
#     # Where in the frame does the peak energy occur?
#     # Piano = early (0.0-0.2), Saxophone = middle/late (0.3-0.8)
#     rms_peak_pos = np.argmax(rms) / len(rms)
#     # How fast does energy drop after peak? (decay rate)
#     peak_idx = np.argmax(rms)
#     if peak_idx < len(rms) - 1:
#         decay = (rms[peak_idx] - rms[-1]) / (rms[peak_idx] + 1e-8)
#     else:
#         decay = 0.0

#     # Spectral flux — rate of change between frames
#     # Piano: high flux at attack, then drops
#     # Saxophone: low, steady flux throughout
#     spec_flux = np.mean(librosa.onset.onset_strength(y=frame, sr=sr))

#     # Flatness — how "noisy" vs "tonal" the sound is
#     # Saxophone has breath noise → higher flatness
#     flatness = np.mean(librosa.feature.spectral_flatness(y=frame))

#     # Bandwidth — piano has wider harmonic spread
#     bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=frame, sr=sr))

#     feature_vector = np.concatenate([
#         mfcc_mean,        # 40
#         mfcc_std,         # 40
#         chroma_mean,      # 12
#         contrast_mean,    # 7
#         [
#             spec_centroid,
#             spec_rolloff,
#             zero_cross,
#             rms_mean,
#             rms_std,
#             rms_max,
#             rms_peak_pos,  # ← KEY: piano peaks early, sax peaks late
#             decay,         # ← KEY: piano decays fast, sax sustains
#             spec_flux,
#             flatness,      # ← KEY: sax has breath noise
#             bandwidth
#         ]   # 11 scalar features
#     ])  # total: 110 features

#     return feature_vector


import librosa
import numpy as np

SAMPLE_RATE = 22050
FRAME_DURATION = 2.0        # 2 seconds — better context for CNN
SILENCE_THRESHOLD = 0.0005

def extract_features(audio_path, frame_duration=FRAME_DURATION):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    frame_samples = int(frame_duration * sr)
    n_frames = len(y) // frame_samples

    frames = []
    timestamps = []

    for i in range(n_frames):
        start = i * frame_samples
        frame = y[start : start + frame_samples]

        if np.max(np.abs(frame)) < SILENCE_THRESHOLD:
            continue

        frames.append(frame)          # raw audio — CNN handles feature extraction
        timestamps.append({
            'start': round(i * frame_duration, 2),
            'end':   round((i + 1) * frame_duration, 2)
        })

    return frames, timestamps         # list of arrays, not np matrix