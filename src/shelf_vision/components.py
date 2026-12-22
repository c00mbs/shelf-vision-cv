"""Connected-components labelling (two-pass union-find) + box geometry."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x_min: int
    y_min: int
    x_max: int  # exclusive
    y_max: int  # exclusive

    @property
    def width(self):
        return self.x_max - self.x_min

    @property
    def height(self):
        return self.y_max - self.y_min

    @property
    def area(self):
        return self.width * self.height

    def iou(self, other: "Box") -> float:
        ix = max(0, min(self.x_max, other.x_max) - max(self.x_min, other.x_min))
        iy = max(0, min(self.y_max, other.y_max) - max(self.y_min, other.y_min))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def as_dict(self):
        return {"x_min": self.x_min, "y_min": self.y_min,
                "x_max": self.x_max, "y_max": self.y_max}


@dataclass
class Component:
    label: int
    area: int
    box: Box
    centroid: tuple  # (x, y) float


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        p = self.parent.setdefault(a, a)
        if p != a:
            self.parent[a] = self.find(p)
            return self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def label_components(binary, connectivity=4):
    """Return (labels grid with 0=background, list[Component] sorted by box)."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if not binary or not binary[0]:
        raise ValueError("empty grid")
    h, w = len(binary), len(binary[0])
    labels = [[0] * w for _ in range(h)]
    uf = _UnionFind()
    next_label = 1
    neighbours = [(-1, 0), (0, -1)] if connectivity == 4 else \
        [(-1, -1), (-1, 0), (-1, 1), (0, -1)]
    for y in range(h):
        for x in range(w):
            if not binary[y][x]:
                continue
            seen = []
            for dx, dy in neighbours:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and labels[ny][nx]:
                    seen.append(labels[ny][nx])
            if not seen:
                labels[y][x] = next_label
                uf.find(next_label)
                next_label += 1
            else:
                chosen = min(seen)
                labels[y][x] = chosen
                for other in seen:
                    uf.union(chosen, other)
    # second pass: resolve roots, gather stats, relabel densely 1..n
    stats = {}
    for y in range(h):
        for x in range(w):
            if labels[y][x]:
                root = uf.find(labels[y][x])
                labels[y][x] = root
                s = stats.setdefault(root, [0, x, y, x, y, 0, 0])
                s[0] += 1
                s[1] = min(s[1], x); s[2] = min(s[2], y)
                s[3] = max(s[3], x); s[4] = max(s[4], y)
                s[5] += x; s[6] += y
    ordered = sorted(stats.items(), key=lambda kv: (kv[1][2], kv[1][1]))
    remap = {old: i + 1 for i, (old, _) in enumerate(ordered)}
    labels = [[remap[v] if v else 0 for v in row] for row in labels]
    comps = []
    for old, (area, x0, y0, x1, y1, sx, sy) in ordered:
        comps.append(Component(
            label=remap[old], area=area,
            box=Box(x0, y0, x1 + 1, y1 + 1),
            centroid=(sx / area, sy / area)))
    return labels, comps
