from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch

def preprocess_fn(audio, config):
    sr = config["sample_rate"]
    hop_length = config["hop_length"]
    db_range = config.get("db_range", 80.0) # not included for this export, but will be for future ones
    expected_frames = 1 + int(config['segment_seconds'] * sr / hop_length)

    power_mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=config['n_fft'], hop_length=hop_length,
        n_mels=config['n_mels'], power=2.0,
    )
    decibels = librosa.power_to_db(power_mel, ref=np.max, top_db=db_range)
    scaled = np.clip((decibels + db_range) / db_range, 0.0, 1.0).astype(np.float32)

    # Ensure fixed number of frames
    if scaled.shape[1] < expected_frames:
        scaled = np.pad(scaled, ((0, 0), (0, expected_frames - scaled.shape[1])))
    else:
        scaled = scaled[:, :expected_frames]

    return torch.from_numpy(scaled).unsqueeze(0)


def analyze_song(model, path, config):
    class_names = config['class_names']
    audio, sr = librosa.load(path, sr=config['sample_rate'], mono=True)

    window_samples = int(config['segment_seconds'] * sr)
    total_samples = len(audio)
    device = next(model.parameters()).device

    window_results = []
    probability_sum = np.zeros(len(class_names))

    with torch.inference_mode():
        for start in range(0, total_samples, window_samples):
            end = min(start + window_samples, total_samples)
            chunk = audio[start:end]

            # Pad the last window if it is shorter than a full segment
            if len(chunk) < window_samples:
                chunk = np.pad(chunk, (0, window_samples - len(chunk)))

            inputs = preprocess_fn(chunk, config)
            if inputs.dim() == 3:
                inputs = inputs.unsqueeze(0)

            logits = model(inputs.to(device))
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            predicted_index = int(np.argmax(probabilities))

            window_results.append({
                'start': start / sr,
                'end': end / sr,
                'genre': class_names[predicted_index],
                'confidence': float(probabilities[predicted_index]),
                'probabilities': probabilities.tolist(),
            })

            # Duration-weighted probability accumulation
            probability_sum += probabilities * ((end - start) / sr)

    genre_probabilities = probability_sum / total_samples * sr
    genre_distribution = {g: float(genre_probabilities[i]) for i, g in enumerate(class_names)}
    genre_distribution = dict(sorted(genre_distribution.items(), key=lambda item: item[1], reverse=True))

    # Merge consecutive windows with the same predicted genre
    genre_periods = defaultdict(list)
    for result in window_results:
        genre = result['genre']
        if genre_periods[genre] and genre_periods[genre][-1]['end'] == result['start']:
            period = genre_periods[genre][-1]
            period['end'] = result['end']
            period['confidence_sum'] += result['confidence']
            period['window_count'] += 1
        else:
            genre_periods[genre].append({
                'start': result['start'],
                'end': result['end'],
                'confidence_sum': result['confidence'],
                'window_count': 1,
            })

    for periods in genre_periods.values():
        for period in periods:
            period['average_confidence'] = period.pop('confidence_sum') / period.pop('window_count')

    return {
        'song': Path(path).name,
        'duration': total_samples / sr,
        'genre_distribution': genre_distribution,
        'genre_periods': dict(genre_periods),
        'windows': window_results,
    }