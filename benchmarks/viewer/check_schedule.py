"""Prove schedule coverage for supported padded sizes, without Unity or a GPU."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2] / 'unity/Assets/CryoSplat'
cs = (root/'Scripts/CryoSplatExplorer.cs').read_text()
shader = (root/'Shaders/SplatSort.compute').read_text()
tile = int(re.search(r'const int tileSize = (\d+);', cs)[1])
assert tile == int(re.search(r'#define TILE (\d+)', shader)[1]) == 512
assert f'[numthreads({tile//2}, 1, 1)]\nvoid CSLocalSort' in shader
assert '&& _sortCount >= 512' in cs
assert 'int j = k >> 1; j >= tile; j >>= 1' in cs
assert 'int k = tile * 2; k <= _sortCount; k <<= 1' in cs
# Within each local pass, cover exactly the original XOR pairs once.
for bit in range(9):
    j = 1 << bit
    left = [lane + (lane & ~(j-1)) for lane in range(tile//2)]
    assert [(l,l+j) for l in left] == [(i,i^j) for i in range(tile) if i < (i^j)]
for exponent in range(25):
    reference = [(k,j) for k in range(1,exponent+1) for j in reversed(range(k))]
    limit = 9 if exponent >= 9 else 0
    actual = [(k,j) for k in range(1,limit+1) for j in reversed(range(k))]
    for k in range(limit+1,exponent+1):
        actual.extend((k,j) for j in reversed(range(limit,k)))
        actual.extend((k,j) for j in reversed(range(limit)))
    assert actual == reference
print('PASS: 9 local pair maps and 25 padded network schedules')
