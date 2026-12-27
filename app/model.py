import pathlib
import json
import torch
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / 'models' / 'exported_gtzan_cnn.pt2'

def load_model():
    extra_files = {"config.json": ""}
    ep = torch.export.load(MODEL_PATH, extra_files=extra_files)
    config = json.loads(extra_files["config.json"])
    return ep.module(), config


