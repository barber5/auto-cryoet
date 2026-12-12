"""Losslessly pack v0.7 graphics records. The input and manifest are never modified."""
import argparse
import hashlib
from pathlib import Path
import struct
import zlib

STRIDE = 96
BLOCK = 4096
MAGIC = b'CSZ1'

def candidates(data):
    yield data
    v = int.from_bytes(data, 'little')
    low = int.from_bytes(b'\x01\0\0\0' * (len(data)//4), 'little')
    rotated = (((v << 1) & (low * 0xfffffffe)) | ((v >> 31) & low)).to_bytes(len(data), 'little')
    def transpose(buf):
        return b''.join(buf[i::STRIDE] for b in range(4) for i in range(b, STRIDE, 4))
    yield transpose(rotated)
    yield b''.join(rotated[b::4] for b in range(4))
    yield transpose((v ^ (v >> (8*STRIDE))).to_bytes(len(data), 'little'))

def encode(source, dest):
    dest.write(MAGIC + bytes(36))
    digest = hashlib.sha256()
    count = 0
    choices = [0]*4
    while data := source.read(STRIDE * BLOCK):
        if len(data) % STRIDE:
            raise ValueError('Incomplete 96-byte record')
        count += len(data)//STRIDE
        if count > 16777216:
            raise ValueError('Viewer sort limit exceeded')
        digest.update(data)
        best = data
        mode = 0
        for i, candidate in enumerate(candidates(data)):
            if i:
                codec = zlib.compressobj(6, wbits=-15)
                payload = codec.compress(candidate) + codec.flush()
                if len(payload) < len(best):
                    best, mode = payload, i
        choices[mode] += 1
        dest.write(struct.pack('<BI', mode, len(best)))
        dest.write(best)
    if not count:
        raise ValueError('Empty input')
    end = dest.tell()
    dest.seek(4)
    dest.write(struct.pack('<I', count) + digest.digest())
    dest.seek(end)
    return choices

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.csz':
        parser.error('Output must end in .csz')
    with args.source.open('rb') as src, args.output.open('xb') as dst:
        try:
            modes = encode(src, dst)
        except BaseException:
            args.output.unlink()
            raise
    print(args.source.stat().st_size, '->', args.output.stat().st_size, 'bytes, block counts', modes)
