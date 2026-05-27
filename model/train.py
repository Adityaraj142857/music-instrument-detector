"""
Train the instrument classifier.

Expected folder structure in data/training/:
    data/training/
        guitar/        <- .wav or .mp3 files of guitar
        piano/         <- .wav or .mp3 files of piano
        drums/         <- .wav or .mp3 files of drums
        bass/          <- ...
        tabla/
        sitar/
        (any instrument name you want)

Each file can be a short clip (1–10 seconds) or a long recording —
the extractor slices it into 1-second frames automatically.

Run from project root:
    python model/train.py
"""

import os
import sys
import pickle
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Add app/ to path so we can import features.py
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'app'))
from features import extract_features

TRAINING_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'training')
MODEL_PATH   = os.path.join(os.path.dirname(__file__), 'instrument_clf.pkl')

SUPPORTED_EXTS = {'.wav', '.mp3', '.flac', '.ogg'}


def load_training_data(data_dir):
    """
    Walk data/training/<instrument>/ folders.
    Returns X (features) and y (labels) arrays.
    """

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Training data directory not found: {data_dir}")

    instruments = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not instruments:
        raise ValueError(
            f"No instrument folders found in {data_dir}.\n"
            "Create subfolders named after each instrument and put audio files in them.\n"
            "Example: data/training/guitar/, data/training/piano/"
        )

    print(f"Found {len(instruments)} instruments: {instruments}\n")

    X, y = [], []
    expected_size = None  # set by first valid feature vector

    for instrument in instruments:
        instrument_dir = os.path.join(data_dir, instrument)
        audio_files = [
            f for f in os.listdir(instrument_dir)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
        ]

        if not audio_files:
            print(f"  WARNING: No audio files in {instrument_dir} — skipping")
            continue

        print(f"  {instrument}: {len(audio_files)} files")
        n_frames = 0

        for filename in audio_files:
            filepath = os.path.join(instrument_dir, filename)
            try:
                features, _ = extract_features(filepath)
                if len(features) == 0:
                    print(f"    Skipping (silent): {filename}")
                    continue

                if expected_size is None:
                    expected_size = features.shape[1]

                if features.shape[1] != expected_size:
                    print(f"    Skipping (wrong feature size {features.shape[1]} != {expected_size}): {filename}")
                    continue

                for fv in features:
                    X.append(fv)
                    y.append(instrument)
                n_frames += len(features)

            except Exception as e:
                print(f"    ERROR on {filename}: {e}")

        print(f"    → {n_frames} total frames extracted")

    if not X:
        raise ValueError("No training data could be extracted. Check your audio files.")

    return np.array(X), np.array(y)


from sklearn.utils import resample

def balance_classes(X, y, max_per_class=3500, min_per_class=1500, seed=42):
    """
    Cap classes above max_per_class.
    Oversample classes below min_per_class by repeating samples.
    Leave everything in between untouched.
    """
    unique_classes = np.unique(y)
    X_balanced, y_balanced = [], []

    for cls in unique_classes:
        mask = y == cls
        X_cls = X[mask]
        y_cls = y[mask]
        current = len(X_cls)

        if current > max_per_class:
            # Undersample — randomly pick max_per_class
            X_cls, y_cls = resample(X_cls, y_cls,
                                     n_samples=max_per_class,
                                     random_state=seed,
                                     replace=False)
        elif current < min_per_class:
            # Oversample — repeat existing samples with replacement
            X_cls, y_cls = resample(X_cls, y_cls,
                                     n_samples=min_per_class,
                                     random_state=seed,
                                     replace=True)
        # else: leave untouched

        X_balanced.append(X_cls)
        y_balanced.append(y_cls)

    X_out = np.vstack(X_balanced)
    y_out = np.concatenate(y_balanced)

    # Shuffle
    idx = np.random.RandomState(seed).permutation(len(X_out))
    return X_out[idx], y_out[idx]

# In your train() function, replace the undersample call with:



def train():
    print("=" * 50)
    print("Instrument Classifier — Training")
    print("=" * 50)

    print(f"\nLoading data from: {TRAINING_DIR}\n")
    X, y = load_training_data(TRAINING_DIR)
    X, y = balance_classes(X, y, max_per_class=3500, min_per_class=1500)

    print(f"\nTotal frames: {len(X)}")
    print(f"Feature vector size: {X.shape[1]}")

    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for inst, count in zip(unique, counts):
        print(f"  {inst:20s}: {count} frames")

    # Warn if very imbalanced
    if max(counts) / min(counts) > 5:
        print("\n  WARNING: Dataset is imbalanced (some instruments have 5x more frames).")
        print("  Consider adding more samples for underrepresented instruments.")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Train/test split — stratified to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print(f"\nTraining on {len(X_train)} frames, testing on {len(X_test)} frames")
    print("Training XGBoost... (this may take a few minutes)")

    clf = XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    print("\n" + "=" * 50)
    print("Evaluation on held-out test set:")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'classifier': clf, 'label_encoder': le}, f)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Instruments in model: {list(le.classes_)}")
    print("\nYou can now run the Flask server:")
    print("  python app/main.py")


if __name__ == '__main__':
    train()
