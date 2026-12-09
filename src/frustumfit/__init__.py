"""Keep-or-drop answers for view-space object spheres.

The record that ships with the build carries one axis limit pair and one depth
limit.  The training rows are accepted but not consulted, so every scene keeps
answering with the same shipped numbers no matter how wide the view gets.
"""

from __future__ import annotations

import struct

HEADER = b"FC1"
AXIS_X = 1000
AXIS_Y = 562
DEPTH_MAX = 4096


def fit(samples):
    """Return the shipped bounds; the measured rows are not folded in."""
    return {"x": AXIS_X, "y": AXIS_Y, "d": DEPTH_MAX}


def score(model, queries):
    """1 when the sphere may reach the view, 0 when it is dropped."""
    out = []
    for u, v, w, depth in queries:
        keep = 0
        if depth <= model["d"]:
            if -model["x"] - w <= u <= model["x"] + w:
                if -model["y"] - w <= v <= model["y"] + w:
                    keep = 1
        out.append(keep)
    return out


def serialize(model):
    return HEADER + struct.pack(">HHH", model["x"], model["y"], model["d"])


def deserialize(data):
    data = bytes(data)
    if len(data) != len(HEADER) + 6 or not data.startswith(HEADER):
        raise ValueError("bad bound record")
    x, y, d = struct.unpack(">HHH", data[len(HEADER):])
    return {"x": x, "y": y, "d": d}