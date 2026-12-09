"""Benchmark the shipped culling record against a wide and a narrow view.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
    python tools/bench.py --scale both
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from frustumfit import deserialize, fit, score, serialize  # noqa: E402

ACC_MIN = 0.93
SIZE_MAX = 48

TAN_X = 550
TAN_Y = 310

SCENES = {
    "small": {"objects": 130, "dmin": 300, "dmax": 900, "spread": 0.45, "depth_cap": 1100},
    "large": {"objects": 260, "dmin": 250, "dmax": 5200, "spread": 1.75, "depth_cap": 2600},
}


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


def run(scale, seed):
    options = dict(SCENES[scale])
    queries, truth = make_scene(seed, **options)
    samples = [(u, v, w, d, label) for (u, v, w, d), label in zip(queries, truth)]
    data = serialize(fit(samples))
    preds = score(deserialize(data), queries)
    acc = accuracy(preds, truth)
    passed = acc >= ACC_MIN and len(data) <= SIZE_MAX
    print(
        "scale=%-5s spheres=%3d kept=%.3f accuracy=%.4f (min %.2f) size=%3d bytes (max %d) pass=%s"
        % (
            scale,
            options["objects"],
            sum(truth) / len(truth),
            acc,
            ACC_MIN,
            len(data),
            SIZE_MAX,
            passed,
        )
    )
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description="culling record benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    return 0 if all(run(scale, args.seed) for scale in scales) else 1


if __name__ == "__main__":
    sys.exit(main())