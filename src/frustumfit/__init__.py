"""Keep-or-drop answers for view-space object spheres.

The shipped build used one fixed axis limit pair and one fixed depth limit, so
wide and deep views were culled against numbers that no longer matched them.

The record fitted here still has the same three quantities -- an half-extent
along each screen axis and a far depth -- but the values are measured from the
rows instead of baked in.  Each row is reduced to the margin it leaves outside
the sphere on each axis, ``(|u| - w, |v| - w, depth)``; a sphere is dropped
exactly when one of those three margins is over its limit.  ``fit`` takes the
smallest box that encloses every kept row, then pushes each face outwards to
just short of the nearest dropped row that lies inside the other two faces.  The
widened face therefore keeps every training row correct while making room for
the scene around it, and the limits keep their meaning as the view opens and
the depth range stretches.

The record is written as a fixed-width header plus three unsigned 32-bit
limits, so its size is constant (15 bytes) whatever the scene scale.
"""

from __future__ import annotations

import struct

HEADER = b"FC2"
_RECORD = struct.Struct(">III")

# A few passes are enough for the boxes to settle; they only move outwards.
_PASSES = 8


def _margins(u, v, w, d):
    """How far outside each limit the sphere's centre may sit."""
    return max(0, abs(u) - w), max(0, abs(v) - w), d


def fit(samples):
    """Measure the axis and depth limits from the labelled rows.

    ``samples`` rows are ``(u, v, w, depth, label)``.  The result is the
    tightest box that still answers every training row correctly.
    """
    kept = []
    dropped = []
    for u, v, w, d, label in samples:
        margins = _margins(u, v, w, d)
        if label:
            kept.append(margins)
        else:
            dropped.append(margins)

    if not kept:
        # Nothing was seen: trust no sphere, and keep the far plane below
        # every depth that was measured (never below zero).
        depths = [d for _u, _v, _w, d, _label in samples]
        far = max(0, min(depths) - 1) if depths else 0
        return {"x": 0, "y": 0, "d": far}

    x = max(m[0] for m in kept)
    y = max(m[1] for m in kept)
    d = max(m[2] for m in kept)

    for _ in range(_PASSES):
        changed = False
        # Face x: the nearest dropped row that is already inside y and depth
        # bounds where the face would have to land.  Move to just short of it.
        edge = [m[0] for m in dropped if m[0] > x and m[1] <= y and m[2] <= d]
        if edge:
            limit = min(edge) - 1
            if limit > x:
                x = limit
                changed = True
        edge = [m[1] for m in dropped if m[1] > y and m[0] <= x and m[2] <= d]
        if edge:
            limit = min(edge) - 1
            if limit > y:
                y = limit
                changed = True
        edge = [m[2] for m in dropped if m[2] > d and m[0] <= x and m[1] <= y]
        if edge:
            limit = min(edge) - 1
            if limit > d:
                d = limit
                changed = True
        if not changed:
            break

    return {"x": x, "y": y, "d": d}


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
    return HEADER + _RECORD.pack(model["x"], model["y"], model["d"])


def deserialize(data):
    data = bytes(data)
    if len(data) != len(HEADER) + _RECORD.size or not data.startswith(HEADER):
        raise ValueError("bad bound record")
    x, y, d = _RECORD.unpack(data[len(HEADER):])
    return {"x": x, "y": y, "d": d}
