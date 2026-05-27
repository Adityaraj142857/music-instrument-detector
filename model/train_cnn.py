"""
Train CNN classifier on mel spectrograms.
Replaces train.py / XGBoost entirely.

Run: python model/train_cnn.py
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import librosa
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.cnn_model import InstrumentCNN

# ── Config ────────────────────────────────────────────
TRAINING_DIR  = 'data/training'
MODEL_PATH    = 'model/instrument_cnn.pt'
LABELS_PATH   = 'model/labels.json'

SAMPLE_RATE   = 22050
DURATION      = 2.0          # seconds per clip fed to CNN
N_MELS        = 128
HOP_LENGTH    = 512
N_FFT         = 2048

BATCH_SIZE    = 64
EPOCHS        = 40
LR            = 1e-3
MAX_PER_CLASS = 3500
MIN_PER_CLASS = 1500

DEVICE = (
    'mps' if torch.backends.mps.is_available()
    else 'cuda' if torch.cuda.is_available()
    else 'cpu'
)
# ─────────────────────────────────────────────────────


def load_clip_as_melspec(filepath):
    """Load audio and return mel spectrogram as 2D numpy array."""
    y, sr = librosa.load(filepath, sr=SAMPLE_RATE, mono=True,
                         duration=DURATION)

    # Pad if shorter than DURATION
    target_len = int(DURATION * SAMPLE_RATE)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))

    if np.max(np.abs(y)) < 0.0005:
        return None   # silent

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS,
        n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Normalise to [0, 1]
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_db.astype(np.float32)


class InstrumentDataset(Dataset):
    def __init__(self, specs, labels, augment=False):
        self.specs   = specs
        self.labels  = labels
        self.augment = augment

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, idx):
        mel = self.specs[idx].copy()
        if self.augment:
            mel = augment_spec(mel)
        return torch.tensor(mel).unsqueeze(0), self.labels[idx]


def load_data(data_dir):
    instruments = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    print(f"Found {len(instruments)} instruments: {instruments}\n")

    SUPPORTED = {'.wav', '.mp3', '.flac', '.ogg'}
    specs, labels = [], []

    for instrument in instruments:
        inst_dir = os.path.join(data_dir, instrument)
        files = [f for f in os.listdir(inst_dir)
                 if os.path.splitext(f)[1].lower() in SUPPORTED]

        print(f"  {instrument}: {len(files)} files", end='', flush=True)
        n = 0
        for fname in files:
            mel = load_clip_as_melspec(os.path.join(inst_dir, fname))
            if mel is None:
                continue
            specs.append(mel)
            labels.append(instrument)
            n += 1
        print(f" → {n} clips loaded")

    return specs, labels


def balance(specs, labels, max_per=MAX_PER_CLASS, min_per=MIN_PER_CLASS, seed=42):
    """Undersample large classes, oversample small ones."""
    rng = np.random.RandomState(seed)
    from collections import defaultdict
    buckets = defaultdict(list)
    for i, lbl in enumerate(labels):
        buckets[lbl].append(i)

    idx_out = []
    for lbl, idxs in buckets.items():
        idxs = np.array(idxs)
        if len(idxs) > max_per:
            idxs = rng.choice(idxs, max_per, replace=False)
        elif len(idxs) < min_per:
            idxs = rng.choice(idxs, min_per, replace=True)
        idx_out.extend(idxs.tolist())

    rng.shuffle(idx_out)
    return [specs[i] for i in idx_out], [labels[i] for i in idx_out]
# Add this function before train()
def augment_spec(mel):
    """Random augmentation applied during training only."""
    # Time masking — blank out random time columns
    t_mask = np.random.randint(0, mel.shape[1] // 4)
    t_start = np.random.randint(0, mel.shape[1] - t_mask + 1)
    mel[:, t_start:t_start + t_mask] = 0

    # Frequency masking — blank out random mel rows
    f_mask = np.random.randint(0, mel.shape[0] // 8)
    f_start = np.random.randint(0, mel.shape[0] - f_mask + 1)
    mel[f_start:f_start + f_mask, :] = 0

    # Random volume shift
    mel = mel * np.random.uniform(0.8, 1.2)
    return np.clip(mel, 0, 1)



def train():
    print("=" * 50)
    print("Instrument CNN — Training")
    print(f"Device: {DEVICE}")
    print("=" * 50 + "\n")

    specs, labels = load_data(TRAINING_DIR)
    specs, labels = balance(specs, labels)

    le = LabelEncoder()
    y = le.fit_transform(labels)
    n_classes = len(le.classes_)

    X_train, X_val, y_train, y_val = train_test_split(
        specs, y, test_size=0.15, random_state=42, stratify=y
    )

    train_ds = InstrumentDataset(X_train, y_train, augment=True)  # augment=True
    val_ds   = InstrumentDataset(X_val,   y_val,   augment=False)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = InstrumentCNN(n_classes).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        total_loss = correct = total = 0
        for X_b, y_b in train_dl:
            X_b = X_b.to(DEVICE)
            y_b = y_b.to(DEVICE)
            opt.zero_grad()
            out  = model(X_b)
            loss = loss_fn(out, y_b)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y_b)
            correct    += (out.argmax(1) == y_b).sum().item()
            total      += len(y_b)
        sched.step()

        # Validate
        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for X_b, y_b in val_dl:
                X_b = X_b.to(DEVICE)
                y_b = y_b.to(DEVICE)
                out  = model(X_b)
                val_correct += (out.argmax(1) == y_b).sum().item()
                val_total   += len(y_b)

        train_acc = correct / total
        val_acc   = val_correct / val_total
        print(f"Epoch {epoch:02d}/{EPOCHS}  "
              f"loss={total_loss/total:.4f}  "
              f"train={train_acc:.3f}  val={val_acc:.3f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state': model.state_dict(),
                        'n_classes': n_classes}, MODEL_PATH)

    # Final report
    print(f"\nBest val accuracy: {best_acc:.3f}")
    print("\nClassification report on validation set:")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    all_preds, all_true = [], []
    with torch.no_grad():
        for X_b, y_b in val_dl:
            out = model(X_b.to(DEVICE))
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_true.extend(y_b)

    print(classification_report(all_true, all_preds, target_names=le.classes_))

    with open(LABELS_PATH, 'w') as f:
        json.dump([str(c) for c in le.classes_], f)

    print(f"Model saved → {MODEL_PATH}")
    print(f"Labels saved → {LABELS_PATH}")


if __name__ == '__main__':
    train()