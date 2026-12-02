"""Generate the extension's PNG icons with only the standard library (gradient rounded square + spark)."""
import struct
import zlib
from pathlib import Path


def png(size: int) -> bytes:
    rows = []
    r_corner = size * 0.22
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            # rounded-rect mask
            dx = max(r_corner - x, 0, x - (size - 1 - r_corner))
            dy = max(r_corner - y, 0, y - (size - 1 - r_corner))
            inside = dx * dx + dy * dy <= r_corner * r_corner
            t = (x + y) / (2 * size)
            r, g, b = int(79 + (124 - 79) * t), int(70 + (58 - 70) * t), int(229 + (237 - 229) * t)
            # four-point spark in the middle
            cx, cy = x - size / 2 + 0.5, y - size / 2 + 0.5
            ax, ay = abs(cx) / (size * 0.36), abs(cy) / (size * 0.36)
            spark = (ax**0.5 + ay**0.5) <= 1.0
            if spark:
                r, g, b = 255, 255, 255
            row += bytes([r, g, b, 255 if inside else 0])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


if __name__ == "__main__":
    here = Path(__file__).parent
    for s in (16, 48, 128):
        (here / f"icon{s}.png").write_bytes(png(s))
    print("icons written")
