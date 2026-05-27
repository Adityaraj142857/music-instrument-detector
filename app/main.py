import os
import uuid
from flask import Flask, request, jsonify, send_from_directory
from separator import separate_stems
from features import extract_features
from classifier import load_classifier, predict_instruments, smooth_predictions
from flask_cors import CORS

app = Flask(__name__, static_folder='../static')
CORS(app)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load model once at startup
print("Loading classifier...")
model, classes = load_classifier()
print(f"Classifier loaded. Instruments: {classes}")


@app.route('/')
def index():
    return send_from_directory('../static', 'index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    allowed = {'.mp3', '.wav', '.flac', '.ogg', '.m4a'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        return jsonify({'error': f'Unsupported format. Use: {", ".join(allowed)}'}), 400

    file_id = str(uuid.uuid4())
    filename = f"{file_id}{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # Step 1: Separate into stems
        print(f"[{file_id}] Separating stems...")
        stems = separate_stems(filepath, OUTPUT_FOLDER, file_id)

        # Step 2: Extract features + predict per non-vocal stem
        results = {}
        for stem_name, stem_path in stems.items():
            if stem_name == 'vocals':
                # We skip vocals — Demucs already isolated them
                results['vocals'] = {'note': 'Vocals detected and isolated — skipped for instrument detection'}
                continue

            print(f"[{file_id}] Extracting features from stem: {stem_name}")
            features, timestamps = extract_features(stem_path)

            if len(features) == 0:
                results[stem_name] = {'predictions': [], 'note': 'Stem appears silent'}
                continue

            predictions = predict_instruments(model, classes, features)
            predictions = smooth_predictions(predictions)

            # Attach timestamps to each frame prediction
            timed_predictions = []
            for ts, pred in zip(timestamps, predictions):
                timed_predictions.append({
                    'start': ts['start'],
                    'end': ts['end'],
                    'instruments': pred
                })

            # Aggregate: what % of frames had each instrument as top prediction
            summary = aggregate_summary(predictions)

            results[stem_name] = {
                'summary': summary,
                'timeline': timed_predictions
            }

        return jsonify({'status': 'success', 'file_id': file_id, 'results': results})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)


def aggregate_summary(predictions):
    """
    Count how often each instrument appears as the top prediction
    across all frames. Returns sorted list with percentage.
    """
    counts = {}
    total = len(predictions)

    for frame_preds in predictions:
        if frame_preds:
            top = frame_preds[0]['instrument']
            counts[top] = counts.get(top, 0) + 1

    summary = [
        {
            'instrument': instrument,
            'presence_pct': round((count / total) * 100, 1)
        }
        for instrument, count in counts.items()
    ]
    summary.sort(key=lambda x: x['presence_pct'], reverse=True)
    return summary


if __name__ == '__main__':
    app.run(debug=True, port=5000)
