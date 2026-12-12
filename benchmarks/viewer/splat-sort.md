# CryoSplat draw order

Baseline commit `4b0a3bf`. The renderer uses back-to-front transparency. Even a permutation of equal depths can change a pixel. A generic stable sort can therefore produce a different picture. The acceptance criterion here is the original sequence of **both depth and index**, including the padding. This preserves the existing ordering convention and its limitations, including the finite -1e9 padding sentinel. Inputs assume finite depths greater than that sentinel.

## Reproduce

From the repository root, use Python 3 for the network check. The GPU check needs a Metal-capable Mac with Swift and a device supporting 512 threads per group for the largest experimental variant.

```sh
python3 benchmarks/viewer/check_schedule.py
swiftc -O benchmarks/viewer/sort.swift -o "$TMPDIR/cryo-sort"
"$TMPDIR/cryo-sort"
```

The Swift harness extracts the two comparator bodies from the compute shader, replacing Unity entry signatures, shared storage declarations and barrier syntax with Metal equivalents. It uploads the same unsorted array for each trial. It rotates test order, warms up once, and reports the median of eleven command-buffer GPU durations. Each output is compared with the original global network. A separate Swift sort checks descending depth and the harness verifies the full input permutation. Swift wall time is a reference for CPU sorting only. The checks exclude uploads, CPU encoding, depth generation, shading and display. These are kernel measurements, not Unity frame times or an HLSL compilation test.

## First experiment

A network on 65,536 entries has 136 passes. Each pair differs in one bit. For bit positions 0 through 8, both indices belong to one aligned block of 512. One thread owns both endpoints. Group barriers preserve the pass order. The initial 45 passes fit in one dispatch. Seven further merge stages require 28 global passes and seven local finishes. The total is 36 dispatches, with 4 KiB of shared storage per group and no additional global buffer.

[Recorded run](m1-pro.txt) columns after CPU time are tile size / dispatch count followed by GPU milliseconds. Tile 1 is the original global implementation.

| Input | Global ms | 512 ms | 1024 ms |
|---|---:|---:|---:|
| 55,610 synthetic depths | 0.7185 | 0.3787 | 0.3217 |
| 64,150 synthetic depths | 0.9321 | 0.2868 | 0.2350 |
| 64,616 synthetic depths | 0.6301 | 0.2535 | 0.2460 |
| 1,256 repository points, axial | 0.3479 | 0.0851 | 0.0768 |
| 1,256 repository points, oblique | 0.3543 | 0.0850 | 0.0772 |

The published scene counts are proxies. The actual exported buffers are excluded from Git. The two point rows use the checked-in annotation coordinates. The 128 and 256 variants generally lose to 512 at scene scale. The 1024 variant is faster on this machine but needs 512 threads per group. The integrated 512 variant keeps the existing 256-thread requirement. Buffers smaller than 512 use the original path. Disable **Use Tiled Sort** in the Inspector for an A/B comparison.

## Remaining checks

The repository contains Unity assets. Verify import and shader compilation in a Unity 6 URP project. Compare sorted buffers and captured frames for both Inspector settings at fixed views, including a rotated model with a stationary camera. Profile complete frames during orbit. Repeat on a second GPU backend before making portability claims.
