"""Regression tests for repeated phrases. Uses generated chroma only."""
import numpy as np

import key_analyzer as engine


def test_repeated_phrases():
    sr = engine.SAMPLE_RATE
    rate = sr / engine.HOP_LENGTH
    rng = np.random.default_rng(42)

    def phrase():
        # Vary the harmony on each beat without using a recording.
        roots = rng.choice([0, 2, 4, 5, 7, 9], 20)
        intervals = np.array([4 if r in (0, 5, 7) else 3 for r in roots])
        x = np.zeros((12, len(roots)))
        for offset, strength in [(0, 1), (intervals, .6), (7, .7)]:
            x[(roots + offset) % 12, np.arange(len(roots))] = strength
        return np.repeat(x, 6, axis=1)

    a, b, c, d = [phrase() for _ in range(4)]
    length = a.shape[1] / rate

    def check(delta, return_phrase, reverse_evidence=True):
        shifted = np.roll(b, delta, axis=0)
        full = np.concatenate([d, a, b, shifted, np.tile(np.roll(c, delta, axis=0), 3), return_phrase, b, shifted, d], axis=1)
        full[:, -d.shape[1]:] = np.roll(d, delta, axis=0)
        full /= full.sum(axis=0)
        candidates = [
            {"time": i * length + 2, "shift": shift, "scale_change_evidence": .03}
            for i, shift in [(3, 6), (7, -delta if reverse_evidence else 5), (9, 6)]
        ]
        return engine.recover_phrase_changes(
            full, full, np.ones(full.shape[1]), sr, full.shape[1] / rate,
            candidates, engine.SENSITIVITY_SETTINGS["標準"],
        )

    for delta in (1, -1):
        result = check(delta, a)
        assert result is not None
        segments, changes = result
        assert [b["shift"] for b in changes] == [delta % 12, -delta % 12, delta % 12]
        assert np.allclose([b["time"] for b in changes], np.array([3, 7, 9]) * length, atol=1)
        assert segments[0]["final_key"] == segments[2]["final_key"]
        assert segments[1]["final_key"] == segments[3]["final_key"]
    assert check(0, a) is None
    assert check(1, phrase()) is None
    assert check(1, a, False) is None
    assert engine._phrase_match(np.ones((12, 600)), 300, rate, 1) is None


if __name__ == "__main__":
    test_repeated_phrases()
    print("Repeated phrase tests passed")
