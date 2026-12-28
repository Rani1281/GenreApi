import logging
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

import soundfile as sf

from .analysis import analyze_song, preprocess_fn
from .model import load_model

MAX_UPLOAD_MB = 50
MAX_SECONDS = 10 * 60
FORMATS = {'.wav': 'wav', '.mp3': 'mp3', '.m4a': 'mov', '.flac': 'flac', '.ogg': 'ogg'}

state = {}


def convert_to_wav(source: Path, target: Path, input_format: str) -> None:
    subprocess.run(
        ['ffmpeg', '-nostdin', '-y', '-f', input_format, '-i', str(source),
         '-t', str(MAX_SECONDS + 1), '-vn', '-map_metadata', '-1', str(target)],
        check=True, capture_output=True, timeout=120,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, config = load_model()              # runs once, at startup

    # Warm-up: the first librosa and torch calls are the slowest
    silence = np.zeros(int(config['segment_seconds'] * config['sample_rate']), dtype=np.float32)
    with torch.inference_mode():
        model(preprocess_fn(silence, config).unsqueeze(0))

    state['model'] = model
    state['config'] = config
    yield
    state.clear()                             # runs at shutdown


app = FastAPI(title='Genre Classifier', lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(file: UploadFile = File(...)):
    name = Path(file.filename or '').name
    suffix = Path(name).suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(400, 'Unsupported file type.')
    if file.size and file.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, 'File is too large.')

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / ('upload' + suffix)
        wav_path = Path(tmp) / 'converted.wav'
        with source.open('wb') as out:
            shutil.copyfileobj(file.file, out)

        try:
            convert_to_wav(source, wav_path, FORMATS[suffix])
            if sf.info(str(wav_path)).duration > MAX_SECONDS:
                raise HTTPException(413, 'Audio is longer than 10 minutes.')
            report = analyze_song(state['model'], wav_path, state['config'])
        except HTTPException:
            raise
        except Exception:
            logging.exception('Analysis failed')
            raise HTTPException(400, 'Could not process this file.')

        report['song'] = name
        return report