"""Verify that added leading silence moves the cues, without changing keys."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import key_analyzer as engine
from test_modulation import render


def test_source_clock():
    assert engine.format_seconds(59.99) == "1:00.0"
    y = render([("CGaF", 0), ("CGaF", 1)])
    pad = 40 * engine.HOP_LENGTH
    sr = engine.SAMPLE_RATE
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clock.wav"
        sf.write(path, y, sr)
        original = engine.analyze_audio_file(path)[-1]
        sf.write(path, np.pad(y, (pad, 0)), sr)
        report, segments, changes, _, details = engine.analyze_audio_file(path)
    assert len(details["転調秒"]) == 1
    stamp = original["転調秒"][0] + pad / sr
    assert abs(details["転調秒"][0] - stamp) < 1e-5
    assert engine.format_seconds(stamp) == changes.iloc[0]["転調位置"] == segments.iloc[1]["開始"]
    assert engine.format_seconds(stamp) in report
    assert original["推定主調"] == details["推定主調"]


if __name__ == "__main__":
    test_source_clock()
    print("Source clock OK")
