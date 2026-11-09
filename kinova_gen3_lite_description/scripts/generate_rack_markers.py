#!/usr/bin/env python3
"""Generate exact DICT_4X4_50 IDs 0/1 with a one-cell white quiet margin.

The first two dictionary codes, also shared with DICT_4X4_1000, are from
OpenCV's modules/objdetect/src/aruco/predefined_dictionaries.hpp:
https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/aruco/predefined_dictionaries.hpp
This writes lossless grayscale PNGs using only the Python standard library.
"""

from pathlib import Path
import struct
import zlib


CODES = {0: (181, 50), 1: (15, 154)}


def write_marker(marker_id, path, cell_pixels=100):
    code = CODES[marker_id]
    # 4 data cells, one black border cell, and one white margin cell per side.
    cells = [[255] * 8 for _ in range(8)]
    for row in range(1, 7):
        for col in range(1, 7):
            cells[row][col] = 0
    for index in range(16):
        cells[2 + index // 4][2 + index % 4] = (
            255 if code[index // 8] & (1 << (7 - index % 8)) else 0)
    side = 8 * cell_pixels
    raw = b''.join(
        b'\x00' + bytes(cells[row // cell_pixels][col // cell_pixels]
                        for col in range(side)) for row in range(side))

    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data +
                struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff))

    path.write_bytes(
        b'\x89PNG\r\n\x1a\n' +
        chunk(b'IHDR', struct.pack('>2I5B', side, side, 8, 0, 0, 0, 0)) +
        chunk(b'IDAT', zlib.compress(raw, level=9)) + chunk(b'IEND', b''))


if __name__ == '__main__':
    target = Path(__file__).resolve().parents[1] / 'models' / 'markers' / 'textures'
    target.mkdir(parents=True, exist_ok=True)
    for marker_id in CODES:
        write_marker(marker_id, target / f'aruco_4x4_50_{marker_id}.png')
