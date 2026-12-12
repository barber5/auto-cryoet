# Measure overdraw at the framebuffer

The viewer now skips a splat before building its screen footprint if even its peak opacity is below the fragment discard threshold. It evaluates the selection highlight and class adjustments first. Every radial weight is at most one. Since 1 − exp(−x) ≤ x for nonnegative x, multiplying the peak by the style's radiative gain gives a conservative upper bound. The linear path uses a gain of one. The vertex thresholds 0.0118, 0.0078 and 0.0049 leave room for half rounding relative to the existing fragment thresholds 0.012, 0.008 and 0.005. All six vertices agree and the draw order of surviving splats stays unchanged.

[Metal raster results](raster-m1-pro.txt) compare four alternatives on the same preprojected primitives. Each cell below is the median of three runs in GPU milliseconds, each with 13 interleaved samples per technique after warmup. The readback comparison counts differing RGBA8 bytes and the maximum absolute channel difference. It runs once per configuration per run, outside timing.

| View | Peak multiplier | Existing quad | Whole-splat rejection | Smaller rectangle | Octagon |
|---|---:|---:|---:|---:|---:|
| Cat, near | 0.045 | 1.585 | 0.929 | 0.607 | 1.085 |
| Cat, far | 0.045 | 0.616 | 0.362 | 0.305 | 0.754 |
| Cat, near | 1 | 1.866 | 1.871 | 1.806 | 2.144 |
| Backpack, near | 0.045 | 0.373 | 0.367 | 0.350 | 0.649 |
| Scarf, far | 1 | 0.616 | 0.640 | 0.607 | 1.225 |

Only whole-splat rejection matched every output byte in all twelve configurations in each run. The two strongest speedups depend on a scene with many faint splats. The smaller rectangle bounds the visible radius using the exponential and smoothstep factors. The octagon encloses the offset support ellipse using a triangular factor of its shape matrix. Both alternatives also reject wholly invisible splats. Changing triangle geometry changed pixel values despite the continuous bounds. The experiment does not isolate whether interpolation or coverage rounding dominates. The octagon also triples the vertex count. Both remain benchmark-only.

The [opacity check](opacity-m1-pro.txt) uses the shader's actual rejection function on Metal. It checks 423,936 cases across all styles and both radiative settings, using nonnegative half values below five plus single-precision inputs around half rounding boundaries. No rejected peak passed the original centre threshold. Update this check when changing the fragment opacity curves or the cutoffs.

The raster test uses 1280×720 offscreen Metal draws with a perspective stress workload, the sculpted radial opacity curve, synthetic colors and back-to-front alpha blending. It uses the external fixtures' sigmoid opacity directly or multiplied by the viewer's 0.045 background-class factor. This is a controlled opacity sweep. It omits lighting, classification, Unity overhead and the model-to-screen preparation cost. It does not establish frame-rate improvements on native microscopy exports.

Use Python 3 with NumPy and curl for fixture preparation. The two Swift checks require Metal on macOS.

```sh
work=$(mktemp -d)
python3 benchmarks/viewer/graphics_fixtures.py "$work"
python3 benchmarks/viewer/raster.py "$work" "$work/raster"
swiftc -O benchmarks/viewer/raster.swift -o "$work/draw"
swiftc -O benchmarks/viewer/opacity.swift -o "$work/opacity"
"$work/opacity"
for trial in 1 2 3; do "$work/draw" "$work/raster"; done
```

The three external test inputs are [CC0 graphics fixtures](https://github.com/raymondyfei/SharedTestModels/tree/92aec9410cd3cbc661d4c4e3c5e8c78157357988). Downloads total about 200 MB.
