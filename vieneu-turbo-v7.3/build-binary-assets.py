"""Convert the original mixed.js and voices.js into offline V7.3 test assets."""
import argparse
import base64
import gzip
import json
import struct
import zlib
from pathlib import Path

import numpy as np


def payload(path):
    # The shipped script is a single literal assignment with a Base64 string.
    literal = path.read_text(encoding='utf-8').partition('=')[2].strip().rstrip(';')
    return json.loads(literal.replace("'", '"'))


def pack(path, kind, sections):
    with path.open('wb') as out:
        out.write(struct.pack('<4s3I', b'VTB1', 1, kind, len(sections)))
        offset = 16 + len(sections) * 32
        payloads = []
        for ident, dtype, width, count, raw, packed in sections:
            position = (offset + 255) & ~255
            out.write(struct.pack('<8I', ident, dtype, width, count, position,
                                  len(packed), len(raw), zlib.crc32(raw)))
            payloads.append((position - offset, packed))
            offset = position + len(packed)
        for padding, data in payloads:
            out.write(bytes(padding))
            out.write(data)


def mixed(source, out):
    meta, encoded = payload(source / 'mixed.js')
    packed = base64.b64decode(encoded, validate=True)
    raw = gzip.decompress(packed)
    table = np.asarray(meta, dtype='<u4').tobytes()
    metadata = (1, 4, 4, len(meta)*4, table, table)
    tiled = np.frombuffer(raw, dtype='<u4').copy()
    for i, (_, offset, k, n) in enumerate(meta):
        start = offset//4+256
        for base, cols in ((start, k//64), (start+n*k//64, k*(3 if i%7>=4 else 4)//32)):
            view = tiled[base:base+n*cols]
            view[:] = view.reshape(-1, 64, cols).transpose(0, 2, 1).copy().ravel()
    for name, kind, logical, stored in (
        ('compressed', 1, raw, packed), ('raw', 2, raw, raw),
        ('gpu-ready', 3, tiled.tobytes(), tiled.tobytes()),
    ):
        pack(out / f'mixed-{name}.bin', kind, [metadata, (2, int(kind == 1), 1, len(logical), logical, stored)])


def voices(source, out):
    literal = (source / 'voices.js').read_text(encoding='utf-8').partition('=')[2].strip().rstrip(';')
    profiles, _ = json.JSONDecoder().raw_decode(literal)
    assert len(profiles) == 25
    for dtype, tag, bits in (('<f4', 3, 32), ('<f2', 5, 16)):
        sections = []
        for i, (anchor, frames) in enumerate(profiles.values()):
            values = np.asarray(anchor, dtype=dtype)
            tokens = np.asarray(frames, dtype='<u2')
            assert values.shape == (768,) and tokens.shape[1] == 16 and tokens.max() <= 1024
            for ident, kind, width, array in ((i*2+1, tag, 768, values), (i*2+2, 2, 16, tokens)):
                data = array.tobytes()
                sections.append((ident, kind, width, array.size, data, data))
        pack(out / f'voices-fp{bits}.bin', 4, sections)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Extracted full VieNeu release')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mixed(args.source, args.output)
    voices(args.source, args.output)
