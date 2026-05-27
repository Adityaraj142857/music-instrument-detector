# import os
# import pickle
# import numpy as np
# from scipy.signal import medfilt

# MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'instrument_clf.pkl')

# CONFIDENCE_THRESHOLD = 0.08  # Ignore predictions below 8%
# TOP_N = 3                     # Return top 3 instruments per frame


# def load_classifier():
#     """
#     Load the trained Random Forest classifier from disk.
#     Run model/train.py first to generate this file.
#     """
#     if not os.path.exists(MODEL_PATH):
#         raise FileNotFoundError(
#             f"Model not found at: {MODEL_PATH}\n"
#             "Train the model first:\n"
#             "  cd instrument-detector\n"
#             "  python model/train.py"
#         )

#     with open(MODEL_PATH, 'rb') as f:
#         model_data = pickle.load(f)

#     clf = model_data['classifier']
#     label_encoder = model_data['label_encoder']
#     return clf, label_encoder


# def predict_instruments(clf, label_encoder, features):
#     """
#     Predict instrument for each feature frame.

#     Args:
#         clf:           trained RandomForestClassifier
#         label_encoder: fitted LabelEncoder
#         features:      np.array of shape (n_frames, n_features)

#     Returns:
#         list of lists — for each frame, top N predictions:
#         [
#           [{'instrument': 'guitar', 'confidence': 87.3}, ...],
#           ...
#         ]
#     """
#     if len(features) == 0:
#         return []

#     probas = clf.predict_proba(features)  # shape: (n_frames, n_classes)
#     all_predictions = []

#     for frame_proba in probas:
#         # Sort by probability descending
#         top_indices = np.argsort(frame_proba)[::-1][:TOP_N]

#         frame_preds = []
#         for idx in top_indices:
#             confidence = float(frame_proba[idx])
#             if confidence < CONFIDENCE_THRESHOLD:
#                 break
#             frame_preds.append({
#                 'instrument': label_encoder.classes_[idx],
#                 'confidence': round(confidence * 100, 1)
#             })

#         all_predictions.append(frame_preds)

#     return all_predictions


# def smooth_predictions(predictions, window=3):
#     """
#     Smooth per-frame predictions over time.
#     Removes single-frame glitches — if one frame says 'guitar'
#     but the 2 frames either side say 'sitar', it gets corrected to 'sitar'.
#     Window must be odd: 3 = look 1 frame either side.
#     """
#     if len(predictions) < window:
#         return predictions

#     # Extract top instrument per frame as a string sequence
#     top_instruments = [p[0]['instrument'] if p else 'unknown' for p in predictions]
    
#     # Get all unique instruments and assign integer IDs
#     unique = list(dict.fromkeys(top_instruments))  # preserves order
#     inst_to_id = {inst: i for i, inst in enumerate(unique)}
#     id_to_inst = {i: inst for inst, i in inst_to_id.items()}
    
#     # Median filter over integer-coded sequence
#     coded   = np.array([inst_to_id[i] for i in top_instruments])
#     smoothed = medfilt(coded.astype(float), kernel_size=window).astype(int)
    
#     # Rebuild predictions with smoothed top instrument
#     result = []
#     for i, pred in enumerate(predictions):
#         corrected_inst = id_to_inst.get(smoothed[i], top_instruments[i])
#         if pred and pred[0]['instrument'] != corrected_inst:
#             # Swap top prediction to the smoothed instrument
#             new_pred = [p for p in pred if p['instrument'] == corrected_inst]
#             others   = [p for p in pred if p['instrument'] != corrected_inst]
#             result.append(new_pred + others if new_pred else pred)
#         else:
#             result.append(pred)
    
#     return result

import os
import sys
import json
import numpy as np
import torch
import librosa
from scipy.signal import medfilt

# Project root on path so `model.cnn_model` resolves when running `python app/main.py`
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from model.cnn_model import InstrumentCNN

MODEL_PATH  = os.path.join(os.path.dirname(__file__), '..', 'model', 'instrument_cnn.pt')
LABELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'labels.json')

SAMPLE_RATE  = 22050
DURATION     = 2.0
N_MELS       = 128
HOP_LENGTH   = 512
N_FFT        = 2048
CONFIDENCE_THRESHOLD = 0.08
TOP_N        = 3

DEVICE = (
    'mps'  if torch.backends.mps.is_available() else
    'cuda' if torch.cuda.is_available() else 'cpu'
)


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"CNN model not found at {MODEL_PATH}\n"
            "Run: python model/train_cnn.py"
        )
    with open(LABELS_PATH) as f:
        classes = json.load(f)

    ckpt  = torch.load(MODEL_PATH, map_location=DEVICE)
    model = InstrumentCNN(ckpt['n_classes']).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, classes


def _frame_to_melspec(frame, sr):
    target = int(DURATION * sr)
    if len(frame) < target:
        frame = np.pad(frame, (0, target - len(frame)))
    mel = librosa.feature.melspectrogram(
        y=frame[:target], sr=sr,
        n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_db.astype(np.float32)


def predict_instruments(model, classes, features):
    """
    features: list of raw audio frames (numpy arrays) — 
    NOTE: classifier.py now receives raw frames, not MFCC vectors.
    Update features.py to return raw frames alongside timestamps.
    """
    if len(features) == 0:
        return []

    # Build batch of mel spectrograms
    specs = []
    for frame in features:
        mel = _frame_to_melspec(frame, SAMPLE_RATE)
        specs.append(torch.tensor(mel).unsqueeze(0))

    batch = torch.stack(specs).to(DEVICE)   # (N, 1, n_mels, time)

    with torch.no_grad():
        logits = model(batch)
        probas = torch.softmax(logits, dim=1).cpu().numpy()

    all_predictions = []
    for frame_proba in probas:
        top_indices = np.argsort(frame_proba)[::-1][:TOP_N]
        frame_preds = [
            {'instrument': classes[i], 'confidence': round(float(frame_proba[i]) * 100, 1)}
            for i in top_indices
            if frame_proba[i] >= CONFIDENCE_THRESHOLD
        ]
        all_predictions.append(frame_preds)

    return all_predictions


def smooth_predictions(predictions, window=3):
    """Median-filter top instrument across frames to remove single-frame glitches."""
    if len(predictions) < window:
        return predictions

    top_instruments = [p[0]['instrument'] if p else 'unknown' for p in predictions]
    unique = list(dict.fromkeys(top_instruments))
    inst_to_id = {inst: i for i, inst in enumerate(unique)}
    id_to_inst = {i: inst for inst, i in inst_to_id.items()}

    coded = np.array([inst_to_id[i] for i in top_instruments])
    smoothed = medfilt(coded.astype(float), kernel_size=window).astype(int)

    result = []
    for i, pred in enumerate(predictions):
        corrected_inst = id_to_inst.get(smoothed[i], top_instruments[i])
        if pred and pred[0]['instrument'] != corrected_inst:
            new_pred = [p for p in pred if p['instrument'] == corrected_inst]
            others = [p for p in pred if p['instrument'] != corrected_inst]
            result.append(new_pred + others if new_pred else pred)
        else:
            result.append(pred)
    return result