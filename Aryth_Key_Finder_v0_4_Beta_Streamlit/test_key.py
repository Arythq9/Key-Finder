"""End-to-end WAV key checks. Run with python test_key.py."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import key_analyzer as engine
from test_modulation import CHORDS

# Major progressions in C and minor progressions in A before transposition.
PATTERNS = (
    ('FGCGCaGC', 'aeFGadEa'), ('CdGCeFGC', 'aGdEFCGa'),
    ('CaFdGCGC', 'adGaFEEa'), ('CGeaFGGC', 'aFCGdeEa'),
    ('dGCeFaGC', 'aGaedEGa'), ('FCaGdGCC', 'aGFaedEa'),
    ('CFCGdaGC', 'FGeaadEa'), ('CGaFeFGC', 'aFdaGEFa'),
    ('CeFdGCGC', 'aeGaFGEa'), ('CFaGFGCC', 'aCFedEEa'),
    ('CaGeFdGC', 'aGFeGFEa'), ('FGeadGCC', 'adFGaeEa'),
)


def track(pattern, shift, seed):
    rng = np.random.default_rng(seed)
    sr = engine.SAMPLE_RATE
    t = np.arange(int(sr * (0.86 + seed % 5 * 0.08))) / sr
    env = np.minimum(1, t * 60) * np.exp(-1.4 * t)
    tuning = rng.uniform(-0.22, 0.22)
    chords = {**CHORDS, 'E': (4, 8, 11)}
    out = []
    for i, symbol in enumerate(pattern * 2):
        root, third, fifth = chords[symbol]
        block = rng.normal(0, 0.008, len(t))
        for note in [root - 12, root + (12 if i % 3 == 0 else 0), third, fifth]:
            phase = 2 * np.pi * 440 * 2 ** ((48 + note + shift + tuning - 69) / 12) * t
            block += rng.uniform(0.08, 0.16) * env * (np.sin(phase) + 0.27*np.sin(2*phase))
        for beat in (0, len(t)//2):
            block[beat:beat+1500] += 0.16*np.exp(-50*t[:1500])*np.sin(390*t[:1500])
        out.append(block)
    return np.concatenate(out)


def run():
    correct = 0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'fixture.wav'
        for j, pair in enumerate(PATTERNS):
            for mode, pattern in enumerate(pair):
                shift = j - 5
                target = (shift+9)%12 + 12 if mode else shift%12
                sf.write(path, track(pattern, shift, 2*j+mode), engine.SAMPLE_RATE)
                details = engine.analyze_audio_file(path)[-1]
                expected = engine.key_name(target, '♯優先')
                actual = details['推定主調']
                correct += actual == expected
                print(pattern, expected, actual, flush=True)
    print(f'{correct}/24')
    return correct


if __name__ == '__main__':
    assert run() == 24
