"""Public acceptance tests for sec20-frustum-cull-accuracy (multi-objective)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _candidate in (
    _HERE.parents[1] / "src",
    _HERE.parents[2] / "sec20-frustum-cull-accuracy" / "src",
):
    if (_candidate / "frustumfit" / "__init__.py").is_file():
        sys.path.insert(0, str(_candidate))
        break

import frustumfit as mod  # noqa: E402

ACC_MIN = 0.93
SIZE_MAX = 48

TAN_X = 550
TAN_Y = 310


def make_scene(seed, objects=180, dmin=200, dmax=900, spread=0.50, depth_cap=None):
    """Deterministic view-space spheres plus the geometrically correct answer."""
    rng = random.Random(seed)
    cap = dmax if depth_cap is None else depth_cap
    queries = []
    truth = []
    for _ in range(objects):
        depth = rng.randint(dmin, dmax)
        span_x = max(1, int(spread * TAN_X * depth / 1000))
        span_y = max(1, int(spread * TAN_Y * depth / 1000))
        u = rng.randint(-span_x, span_x)
        v = rng.randint(-span_y, span_y)
        w = max(1, int(depth * (0.05 + rng.random() * 0.08)))
        visible = 1 if (abs(u) <= TAN_X + w and abs(v) <= TAN_Y + w and depth <= cap) else 0
        queries.append((u, v, w, depth))
        truth.append(visible)
    return queries, truth


def accuracy(preds, truth):
    if len(preds) != len(truth) or not truth:
        return 0.0
    hits = 0
    for pred, real in zip(preds, truth):
        if (1 if pred else 0) == (1 if real else 0):
            hits += 1
    return hits / len(truth)


def _evaluate(seed, **kwargs):
    queries, truth = make_scene(seed, **kwargs)
    samples = [(u, v, w, d, label) for (u, v, w, d), label in zip(queries, truth)]
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, queries)
    assert len(preds) == len(queries)
    assert all(pred in (0, 1) for pred in preds)
    assert mod.score(restored, queries) == preds
    return accuracy(preds, truth), len(data), queries, truth, model, restored


def _check(seed, **kwargs):
    acc, size, queries, truth = _evaluate(seed, **kwargs)[:4]
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    return acc, size, queries, truth


def test_public_wide_view():
    acc, size, queries, truth = _check(101, objects=220, dmin=250, dmax=5200, spread=1.75, depth_cap=2600)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    assert 0.15 <= sum(truth) / len(truth) <= 0.85


def test_public_roundtrip_keeps_decisions():
    acc, size, queries, truth, model, restored = _evaluate(
        113, objects=240, dmin=220, dmax=4800, spread=1.60, depth_cap=2400
    )
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    assert mod.score(restored, queries) == mod.score(model, queries)


def test_public_bytes_are_stable():
    acc, size, queries, truth, model, restored = _evaluate(
        127, objects=200, dmin=300, dmax=4400, spread=1.90, depth_cap=2200
    )
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    assert mod.serialize(restored) == mod.serialize(model)


def test_public_two_scene_sizes():
    for seed, kwargs in (
        (139, {"objects": 160, "dmin": 400, "dmax": 6000, "spread": 2.10, "depth_cap": 3000}),
        (149, {"objects": 300, "dmin": 150, "dmax": 3600, "spread": 1.55, "depth_cap": 1800}),
    ):
        acc, size, queries, truth = _evaluate(seed, **kwargs)[:4]
        assert acc >= ACC_MIN
        assert size <= SIZE_MAX


def test_public_thin_spheres_off_axis():
    acc, size, queries, truth = _check(157, objects=260, dmin=180, dmax=5600, spread=1.95, depth_cap=2800)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX