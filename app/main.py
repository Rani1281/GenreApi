import logging
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

from .analysis import analyze_song, preprocess_fn
from .model import load_model

ALLOWED_SUFFIXES = {'.wav', '.mp3', '.m4a', '.flac', '.ogg'}

state = {}


def convert_to_wav(source: Path, target: Path) -> None:
    subprocess.run(
        ['ffmpeg', '-y', '-i', str(source), '-vn', '-map_metadata', '-1', str(target)],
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
    if suffix not in ALLOWED_SUFFIXES:
        supported = ', '.join(sorted(ALLOWED_SUFFIXES))
        raise HTTPException(status_code=400, detail='Supported formats: ' + supported)

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / ('upload' + suffix)
        with source.open('wb') as out:
            shutil.copyfileobj(file.file, out)

        try:
            if suffix == '.wav':
                wav_path = source
            else:
                wav_path = Path(tmp) / 'converted.wav'
                convert_to_wav(source, wav_path)

            report = analyze_song(state['model'], wav_path, state['config'])
        except subprocess.CalledProcessError as error:
            logging.error(error.stderr.decode(errors='replace'))
            raise HTTPException(status_code=400, detail='Could not convert this file.')
        except Exception:
            logging.exception('Analysis failed')
            raise HTTPException(status_code=400, detail='Could not analyze this file.')

        report['song'] = name                 # keep the original file name
        return report