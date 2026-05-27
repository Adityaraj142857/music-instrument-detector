# 🎵 Instrument Detector

Detect musical instruments in any song — including Bollywood — with per-second timestamps and confidence scores. Built with Demucs source separation + CNN on mel spectrograms.

![Accuracy](https://img.shields.io/badge/accuracy-94.9%25-brightgreen)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Demo

Upload any song → get a unified instrument timeline showing which instrument plays when, with confidence scores per second.

**Supports:** mp3, wav, flac, ogg, m4a  
**Instruments:** Guitar, Piano, Bass, Strings, Flute, Clarinet, Saxophone, Trumpet, Sitar, Tabla, Bansuri, Dhol

---

## How It Works

```
Song input
    │
    ▼
Demucs (htdemucs)          ← separates vocals, drums, bass, other
    │
    ├── drums.wav
    ├── bass.wav
    └── other.wav
         │
         ▼
CNN Classifier              ← mel spectrogram → 12-class prediction
    │
    ▼
Per-second timeline         ← instrument + confidence % per frame
```

Vocals are isolated and discarded — Bollywood lyrics don't affect detection.

---

## Results

| Instrument | F1 Score |
|---|---|
| Bansuri | 1.00 |
| Bass | 1.00 |
| Dhol | 1.00 |
| Sitar | 1.00 |
| Tabla | 1.00 |
| Trumpet | 0.95 |
| Saxophone | 0.93 |
| Strings | 0.91 |
| Piano | 0.85 |
| Guitar | 0.83 |
| **Overall** | **0.95** |

Trained on 47,000+ frames across 12 instrument classes.

---

## Stack

| Layer | Tool |
|---|---|
| Source separation | [Demucs htdemucs](https://github.com/facebookresearch/demucs) (Meta) |
| Feature extraction | Librosa — mel spectrograms (128 mel bins, 2s windows) |
| Classifier | 4-layer CNN (PyTorch) with batch norm + dropout |
| Backend | Flask |
| Frontend | Vanilla HTML/CSS/JS |
| Hardware | Runs on CPU, MPS (Apple Silicon), or CUDA |

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Adityaraj142857/music-instrument-detector.git
cd music-instrument-detector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the pretrained model

```bash
# Download instrument_cnn.pt from Releases and place it at:
model/instrument_cnn.pt
model/labels.json
```

### 3. Run

```bash
python app/main.py
# Open http://localhost:5000
```

---

## Train Your Own Model

### Dataset preparation

You need audio from three sources:

| Dataset | Size | Download |
|---|---|---|
| NSynth (Google Magenta) | ~22 GB | [magenta.tensorflow.org/datasets/nsynth](https://magenta.tensorflow.org/datasets/nsynth) |
| IRMAS | 1.8 GB | [zenodo.org/record/1290750](https://zenodo.org/record/1290750) |
| Freesound (Indian instruments) | ~500 MB | Manual — see below |
| Complete Dataset Used | ~5 GB | https://drive.google.com/file/d/1-C7d_tQndccQSoyRp16EOhZuH2MlJe33/view?usp=share_link |

**For Indian instruments (tabla, sitar, bansuri, dhol)** — these are not in western datasets. Download from [freesound.org](https://freesound.org):
- Search: `"tabla solo isolated"`, `"sitar solo clean"`, `"bansuri flute solo"`, `"dhol drum isolated"`
- Download 50–100 WAV clips each
- Place in `data/training/tabla/`, `data/training/sitar/` etc.

### Folder structure

```
data/training/
├── guitar/       ← IRMAS gac + gel + NSynth guitar_acoustic
├── piano/        ← IRMAS pia + NSynth keyboard_acoustic + Freesound phrases
├── bass/         ← NSynth bass_acoustic + bass_electronic
├── strings/      ← IRMAS vio + cel + NSynth string
├── flute/        ← IRMAS flu + NSynth flute_acoustic
├── clarinet/     ← IRMAS cla
├── saxophone/    ← IRMAS sax + Freesound phrases
├── trumpet/      ← IRMAS tru + NSynth brass_acoustic
├── sitar/        ← Freesound only
├── tabla/        ← Freesound only
├── bansuri/      ← Freesound only
└── dhol/         ← Freesound only
```

### Augment and train

```bash
python model/augment.py       # generates pitch-shifted / noise variants
python model/train_cnn.py     # trains CNN, saves model/instrument_cnn.pt
```

Training takes ~15 minutes on Apple M-series MPS.

---

## Project Structure

```
music-instrument-detector/
├── app/
│   ├── main.py          # Flask server + /analyze endpoint
│   ├── separator.py     # Demucs wrapper
│   ├── features.py      # Audio frame extraction
│   └── classifier.py    # CNN inference
├── model/
│   ├── cnn_model.py     # CNN architecture
│   ├── train_cnn.py     # Training script
│   ├── augment.py       # Data augmentation
│   └── instrument_cnn.pt  # Pretrained weights (download from Releases)
├── data/
│   └── training/        # Your training data (not in repo — see above)
├── static/
│   └── index.html       # Frontend
├── requirements.txt
└── README.md
```

---

## Results

### Validation Performance

| Instrument | Precision | Recall | F1 Score |
|---|---|---|---|
| Bansuri | 1.00 | 1.00 | 1.00 |
| Bass | 1.00 | 1.00 | 1.00 |
| Clarinet | 0.94 | 0.92 | 0.93 |
| Dhol | 0.99 | 1.00 | 1.00 |
| Flute | 0.96 | 0.97 | 0.97 |
| Guitar | 0.79 | 0.84 | 0.81 |
| Piano | 0.84 | 0.87 | 0.86 |
| Saxophone | 0.91 | 0.90 | 0.91 |
| Sitar | 1.00 | 1.00 | 1.00 |
| Strings | 0.93 | 0.87 | 0.90 |
| Tabla | 1.00 | 1.00 | 1.00 |
| Trumpet | 0.95 | 0.94 | 0.95 |

### Overall Metrics

| Metric | Score |
|---|---|
| Accuracy | **94%** |
| Macro Average F1 | **0.94** |
| Weighted Average F1 | **0.94** |

Validation performed on **2,727 audio frames** across **12 instrument classes**.

---

## Limitations

- Demucs separates audio into only 4 stems (vocals, drums, bass, other). Instruments that land in the same stem compete and only the dominant one is reported per second.
- Dense polyphonic mixes (3+ instruments at equal volume) will show the loudest instrument only.
- Heavy reverb, distortion, or studio effects reduce accuracy.
- Genre-specific processing (lo-fi, EDM synthesis) may confuse the classifier.

---

## Acknowledgements

- [Demucs](https://github.com/facebookresearch/demucs) by Meta Research
- [NSynth Dataset](https://magenta.tensorflow.org/datasets/nsynth) by Google Magenta
- [IRMAS Dataset](https://zenodo.org/record/1290750) by MTG-UPF
- [Librosa](https://librosa.org) for audio feature extraction

---

## License

MIT