import os
import subprocess


def separate_stems(audio_path, output_folder, file_id):
    song_name = os.path.splitext(os.path.basename(audio_path))[0]

    cmd = [
        'python', '-m', 'demucs.separate',
        '-n', 'htdemucs',
        '-d', 'mps',
        '--out', output_folder,
        audio_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Demucs failed: {result.stderr}")

    # Find whatever folder Demucs actually created
    htdemucs_dir = os.path.join(output_folder, 'htdemucs')
    created_folders = os.listdir(htdemucs_dir)
    print(f"Demucs created folders: {created_folders}")

    # Use the most recently created folder
    stems_dir = os.path.join(htdemucs_dir, sorted(
        created_folders,
        key=lambda f: os.path.getmtime(os.path.join(htdemucs_dir, f))
    )[-1])

    print(f"Looking for stems in: {stems_dir}")

    stems = {}
    for stem_name in ['vocals', 'drums', 'bass', 'other']:
        for ext in ['.wav', '.mp3']:
            stem_path = os.path.join(stems_dir, f'{stem_name}{ext}')
            if os.path.exists(stem_path):
                stems[stem_name] = stem_path
                break

    missing = [s for s in ['vocals', 'drums', 'bass', 'other'] if s not in stems]
    if missing:
        raise RuntimeError(f"Demucs output missing stems: {missing}. Check {stems_dir}")

    return stems