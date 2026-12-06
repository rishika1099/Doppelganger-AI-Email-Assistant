"""Generate the extension's troll-face PNG icons with only the standard library.

The face is drawn from simple shapes (ears, head, hair tuft, eyes, nose, grin) and supersampled
for smooth edges. Run: python extension/icons/make_icons.py
"""
import struct
import zlib
from pathlib import Path

SKIN = (122, 170, 82)
SKIN_DARK = (84, 128, 58)
HAIR = (214, 106, 42)
WHITE = (250, 250, 245)
INK = (35, 40, 30)
MOUTH = (92, 30, 36)
TOOTH = (255, 252, 235)


def ellipse(x, y, cx, cy, rx, ry):
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def triangle(x, y, a, b, c):
    def side(p, q):
        return (x - q[0]) * (p[1] - q[1]) - (p[0] - q[0]) * (y - q[1])

    d1, d2, d3 = side(a, b), side(b, c), side(c, a)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


def color_at(x, y):
    """Colour of the unit-square point (x, y) or None for transparent. Later shapes win."""
    c = None
    # pointy ears
    if triangle(x, y, (0.03, 0.30), (0.24, 0.42), (0.20, 0.62)) or \
       triangle(x, y, (0.97, 0.30), (0.76, 0.42), (0.80, 0.62)):
        c = SKIN_DARK
    # head
    if ellipse(x, y, 0.5, 0.57, 0.36, 0.38):
        c = SKIN
    # wild hair tuft
    for tip, (bl, br) in (((0.26, 0.06), (0.40, 0.50)), ((0.50, 0.0), (0.44, 0.56)), ((0.74, 0.06), (0.50, 0.60))):
        if triangle(x, y, (bl, 0.25), (br, 0.25), tip):
            c = HAIR
    # eyes with pupils looking sideways
    for ex in (0.37, 0.63):
        if ellipse(x, y, ex, 0.47, 0.085, 0.10):
            c = WHITE
        if ellipse(x, y, ex + 0.03, 0.49, 0.04, 0.05):
            c = INK
    # brow ridge
    if 0.355 < y < 0.38 and 0.27 < x < 0.73:
        c = SKIN_DARK
    # big nose
    if ellipse(x, y, 0.5, 0.62, 0.085, 0.07):
        c = SKIN_DARK
    # wide grin with two teeth
    if ellipse(x, y, 0.5, 0.75, 0.22, 0.10) and y > 0.73:
        c = MOUTH
        if (0.40 < x < 0.47 or 0.53 < x < 0.60) and y < 0.80:
            c = TOOTH
    return c


def png(size: int, ss: int = 4) -> bytes:
    rows = []
    for py in range(size):
        row = bytearray([0])
        for px in range(size):
            r = g = b = a = 0
            for sy in range(ss):
                for sx in range(ss):
                    col = color_at((px + (sx + 0.5) / ss) / size, (py + (sy + 0.5) / ss) / size)
                    if col:
                        r, g, b, a = r + col[0], g + col[1], b + col[2], a + 1
            if a:
                row += bytes([r // a, g // a, b // a, 255 * a // (ss * ss)])
            else:
                row += bytes([0, 0, 0, 0])
        rows.append(bytes(row))

    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    here = Path(__file__).parent
    for s in (16, 48, 128):
        (here / f"icon{s}.png").write_bytes(png(s))
    print("icons written")
