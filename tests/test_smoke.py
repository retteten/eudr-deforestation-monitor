"""Synthetic smoke test: one 12 x 12 pixel clearing, through both detectors.

No network, no credentials, no data files. Run with ``pytest tests/`` or
directly with ``python tests/test_smoke.py``. The numbers asserted here are
the ones the README quotes.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eudr_monitor import PixelFeatureEmbeddings, RobustDeforestationDetector  # noqa: E402

FOREST = {"B02": 0.030, "B04": 0.040, "B08": 0.350, "B11": 0.180, "B12": 0.090}
CLEARED = {"B02": 0.090, "B04": 0.150, "B08": 0.240, "B11": 0.300, "B12": 0.280}
SIZE, PATCH, R0, C0 = 64, 12, 26, 26


def _scene(cleared, rng):
    """Uniform forest reflectance plus 0.2% noise; optionally a bare patch."""
    bands = {k: np.full((SIZE, SIZE), v, np.float32) for k, v in FOREST.items()}
    if cleared:
        for k, v in CLEARED.items():
            bands[k][R0:R0 + PATCH, C0:C0 + PATCH] = v
    for k in bands:
        bands[k] += rng.normal(0, 0.002, (SIZE, SIZE)).astype(np.float32)
    return bands


def _timeseries():
    rng = np.random.default_rng(0)
    return {2019: _scene(False, rng), 2024: _scene(True, rng)}


TRUTH = np.zeros((SIZE, SIZE), bool)
TRUTH[R0:R0 + PATCH, C0:C0 + PATCH] = True


def test_index_ensemble_recovers_the_clearing():
    ts = _timeseries()
    flagged = RobustDeforestationDetector(eudr_cutoff=2020).analyze(ts).deforestation_year == 2024
    assert flagged.sum() == 140 and not (flagged & ~TRUTH).any()  # 144 minus 4 filtered corners
    raw = RobustDeforestationDetector(eudr_cutoff=2020, apply_median_filter=False)
    assert (raw.analyze(ts).deforestation_year == 2024).sum() == 144


def test_the_vote_never_blocks_at_the_default_thresholds():
    """The README's honesty claim, checked rather than asserted in prose."""
    det = RobustDeforestationDetector(eudr_cutoff=2020)
    idx = {y: det.compute_indices(b) for y, b in _timeseries().items()}
    drops = np.stack([idx[2019][n] - idx[2024][n] for n in idx[2019]], axis=-1)
    median_passes = np.median(drops, axis=-1) > det.deforest_threshold
    vote_fails = np.sum(drops > det.change_threshold, axis=-1) < det.min_indices_agree
    assert drops.shape[-1] == 4 and median_passes.sum() == 144
    assert (median_passes & vote_fails).sum() == 0


def test_embedding_detector_flags_the_clearing_without_bleeding_at_0_15():
    result = PixelFeatureEmbeddings(eudr_cutoff=2020, change_threshold=0.15).analyze(
        _timeseries(), verbose=False)
    flagged = result.change_year == 2024
    assert flagged.sum() == 144 and not (flagged & ~TRUTH).any()
    # The 21-pixel context window does leak outward, just far below 0.15:
    ring = np.zeros((SIZE, SIZE), bool)
    ring[R0 - 1:R0 + PATCH + 1, C0 - 1:C0 + PATCH + 1] = True
    ring &= ~TRUTH
    assert 0.02 < result.embedding_change[ring].mean() < 0.05


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
