"""PGM/PPM (Netpbm) parsing and writing, stdlib only.

Supports P2/P3 (ASCII) and P5/P6 (binary), maxval 1..65535.
Grayscale images are list[list[int]] rows; colour images are
list[list[tuple[int,int,int]]]. Values are stored at native maxval
(no silent rescaling); helpers convert explicitly.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Image:
    width: int
    height: int
    maxval: int
    channels: int  # 1 gray, 3 rgb
    pixels: list  # rows; ints if channels==1 else (r,g,b) tuples

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height must be positive")
        if not (1 <= self.maxval <= 65535):
            raise ValueError("maxval must be in 1..65535")
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 or 3")
        if len(self.pixels) != self.height or any(len(r) != self.width for r in self.pixels):
            raise ValueError("pixel grid does not match width/height")

    def to_gray(self) -> "Image":
        if self.channels == 1:
            return Image(self.width, self.height, self.maxval, 1,
                         [list(r) for r in self.pixels])
        # ITU-R BT.601 luma, integer arithmetic
        rows = [[(299 * r + 587 * g + 114 * b) // 1000 for (r, g, b) in row]
                for row in self.pixels]
        return Image(self.width, self.height, self.maxval, 1, rows)

    def scaled_to_255(self) -> "Image":
        if self.maxval == 255:
            return Image(self.width, self.height, 255, self.channels,
                         [list(r) for r in self.pixels])
        m = self.maxval
        if self.channels == 1:
            rows = [[round(v * 255 / m) for v in row] for row in self.pixels]
        else:
            rows = [[tuple(round(c * 255 / m) for c in px) for px in row]
                    for row in self.pixels]
        return Image(self.width, self.height, 255, self.channels, rows)


def _tokens(data: bytes):
    """Yield (token_bytes, end_index) skipping whitespace and # comments."""
    i, n = 0, len(data)
    while i < n:
        c = data[i:i + 1]
        if c == b'#':
            while i < n and data[i:i + 1] not in (b'\n', b'\r'):
                i += 1
        elif c.isspace():
            i += 1
        else:
            j = i
            while j < n and not data[j:j + 1].isspace() and data[j:j + 1] != b'#':
                j += 1
            yield data[i:j], j
            i = j


def parse_netpbm(data: bytes) -> Image:
    if len(data) < 2:
        raise ValueError("file too short")
    magic = data[:2]
    if magic not in (b'P2', b'P3', b'P5', b'P6'):
        raise ValueError(f"unsupported magic {magic!r}; expected P2/P3/P5/P6")
    channels = 1 if magic in (b'P2', b'P5') else 3
    ascii_mode = magic in (b'P2', b'P3')
    gen = _tokens(data)
    try:
        m_tok, _ = next(gen)
        assert m_tok == magic
        w_tok, _ = next(gen); h_tok, _ = next(gen); max_tok, end = next(gen)
    except StopIteration:
        raise ValueError("truncated header") from None
    width, height, maxval = int(w_tok), int(h_tok), int(max_tok)
    if width <= 0 or height <= 0 or not (1 <= maxval <= 65535):
        raise ValueError("invalid header values")
    count = width * height * channels
    if ascii_mode:
        vals = []
        for tok, _ in gen:
            vals.append(int(tok))
            if len(vals) == count:
                break
        if len(vals) < count:
            raise ValueError(f"expected {count} samples, got {len(vals)}")
    else:
        # Exactly one whitespace byte separates header from raster (spec).
        start = end + 1
        if start > len(data):
            raise ValueError("missing raster")
        raw = data[start:]
        if maxval < 256:
            if len(raw) < count:
                raise ValueError(f"expected {count} raster bytes, got {len(raw)}")
            vals = list(raw[:count])
        else:
            if len(raw) < 2 * count:
                raise ValueError("raster too short for 16-bit samples")
            vals = [int.from_bytes(raw[2 * i:2 * i + 2], 'big') for i in range(count)]
    if any(v < 0 or v > maxval for v in vals):
        raise ValueError("sample out of range for maxval")
    rows = []
    idx = 0
    for _y in range(height):
        row = []
        for _x in range(width):
            if channels == 1:
                row.append(vals[idx]); idx += 1
            else:
                row.append((vals[idx], vals[idx + 1], vals[idx + 2])); idx += 3
        rows.append(row)
    return Image(width, height, maxval, channels, rows)


def read_image(path) -> Image:
    with open(path, 'rb') as fh:
        return parse_netpbm(fh.read())


def write_image(image: Image, path, binary: bool = True) -> None:
    if image.channels == 1:
        magic = b'P5' if binary else b'P2'
    else:
        magic = b'P6' if binary else b'P3'
    header = magic + f"\n{image.width} {image.height}\n{image.maxval}\n".encode()
    flat = []
    for row in image.pixels:
        for px in row:
            if image.channels == 1:
                flat.append(px)
            else:
                flat.extend(px)
    if binary:
        if image.maxval < 256:
            body = bytes(flat)
        else:
            body = b''.join(v.to_bytes(2, 'big') for v in flat)
        data = header + body
    else:
        lines = [' '.join(str(v) for v in flat[i:i + 12])
                 for i in range(0, len(flat), 12)]
        data = header + ('\n'.join(lines) + '\n').encode()
    with open(path, 'wb') as fh:
        fh.write(data)
