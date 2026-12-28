# from app.analysis import analyze_song
# from app.model import load_model
#
# from pprint import pprint
#
# model, config = load_model()
# report = analyze_song(model, 'song_samples/Led_Zeppelin_Stairway_To_Heaven.mp3', config) # I guess it works with mp3 also
# pprint(report)

import sys

import requests

from plots import plot_genre_distribution, plot_song_timeline

API_URL = 'http://localhost:8000/predict'


def analyze(wav_path: str) -> dict:
    with open(wav_path, 'rb') as f:
        response = requests.post(
            API_URL,
            files={'file': (wav_path, f, 'audio/wav')},
            timeout=120,
        )
    # response.raise_for_status()    # raises an error on 4xx / 5xx
    if not response.ok:
        sys.exit(f"Error {response.status_code}: {response.text}")
    return response.json()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python client/predict.py path/to/song.wav')

    report = analyze(sys.argv[1])
    for genre, p in report['genre_distribution'].items():
        print(genre.ljust(10), round(p, 4))

    plot_genre_distribution(report, top_n=5)
    plot_song_timeline(report, min_label_seconds=20)