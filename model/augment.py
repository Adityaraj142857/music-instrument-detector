"""
Run this once before training to expand your small instrument folders.
Generates pitch-shifted, time-stretched, and noise-added variants.

Run: python model/augment.py
"""

import os
import librosa
import soundfile as sf
import numpy as np

TRAINING_DIR = 'data/training'
SAMPLE_RATE  = 22050

# Only augment instruments with fewer than 150 clips
AUGMENT_THRESHOLD = 150
TARGET_COUNT      = 200   # how many clips to reach per instrument


def augment_file(y, sr):
    """Return 4 augmented variants of one audio clip."""
    variants = []

    # 1. Pitch shift up slightly
    variants.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=2))

    # 2. Pitch shift down slightly
    variants.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=-2))

    # 3. Time stretch (slightly faster)
    stretched = librosa.effects.time_stretch(y, rate=1.1)
    variants.append(stretched)

    # 4. Add light background noise
    noise = np.random.normal(0, 0.003, len(y))
    variants.append(y + noise)

    return variants


def augment_instrument(instrument_dir, current_count):
    files = [f for f in os.listdir(instrument_dir)
             if f.endswith(('.wav', '.mp3', '.flac'))
             and not f.startswith('aug_')]

    added = 0
    needed = TARGET_COUNT - current_count

    for filename in files:
        if added >= needed:
            break

        filepath = os.path.join(instrument_dir, filename)
        try:
            y, sr = librosa.load(filepath, sr=SAMPLE_RATE)
            if np.max(np.abs(y)) < 0.01:
                continue

            for i, variant in enumerate(augment_file(y, sr)):
                if added >= needed:
                    break
                out_name = f"aug_{i}_{filename.replace('.mp3', '.wav')}"
                out_path = os.path.join(instrument_dir, out_name)
                if not os.path.exists(out_path):
                    sf.write(out_path, variant, SAMPLE_RATE)
                    added += 1

        except Exception as e:
            print(f"  Error on {filename}: {e}")

    return added


def main():
    instruments = [d for d in os.listdir(TRAINING_DIR)
                   if os.path.isdir(os.path.join(TRAINING_DIR, d))]

    for instrument in sorted(instruments):
        inst_dir = os.path.join(TRAINING_DIR, instrument)
        files = [f for f in os.listdir(inst_dir)
                 if f.endswith(('.wav', '.mp3', '.flac'))
                 and not f.startswith('aug_')]   # don't count existing augmented
        count = len(files)

        if count >= AUGMENT_THRESHOLD:
            print(f"  {instrument:15s}: {count} clips — skipping (enough data)")
            continue

        print(f"  {instrument:15s}: {count} clips — augmenting to ~{TARGET_COUNT}...")
        added = augment_instrument(inst_dir, count)
        print(f"    → added {added} augmented clips")


if __name__ == '__main__':
    main()