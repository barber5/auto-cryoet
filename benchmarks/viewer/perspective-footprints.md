# Close-up perspective footprints

Enable **Perspective footprints (close-ups)** in the viewer for an A/B comparison. The option is off by default. It changes the projected footprint and the coordinates used for dome shading. Center-depth sorting, lighting, clipping, color and the existing opacity model remain in place. It does not compute a volumetric integral. Orthographic cameras keep their previous behavior.

The original viewer projects a covariance at the splat centre and limits each radius to 115 pixels. On zoom this can compress the visible extent. Perspective also displaces the most visible part of a tilted ellipsoid. We compared the original approximation, uncapped affine projection, and an offset bounding rectangle with per-ray evaluation. The independent reference minimizes distance along a positive camera ray after whitening the 3D covariance. Related work on the same target is [Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency](https://doi.org/10.1111/cgf.70014). We did not benchmark that renderer or adopt its transparency algorithm.

### Derivation

For a camera-space centre at depth t = −z, let J be the pixel Jacobian and C the camera covariance. Use A = J C Jᵀ + pad I, where pad is the existing screen-space antialias variance. Equivalently add pad × (t/f)² to the lateral variances for a camera with equal focal lengths f. Whiten the two screen coordinates in the eigenbasis of A. Let u be the whitened pixel displacement, g the covariance between whitened displacement and relative depth change h = Δz/t, and c = Czz/t². In particular g is J C[:,z]/t expressed in that basis and divided by the projected standard deviations.

On the ray through u, the whitened lateral displacement is (1−h)u. Its squared distance is

    (1−h)² |u|² + (h − (1−h) g·u)² / (c − |g|²).

Minimizing over h gives |u|² / ((1 + g·u)² + (c − |g|²)|u|²). The shader interpolates u and evaluates the denominator per fragment. For cutoff k and d = 1−k²c, the support rectangle has centre k²g/d and componentwise half-width sqrt(k²/d + centre²). This follows by maximizing each lateral coordinate divided by (1−h) over the cutoff ellipsoid. When d < 0.1 the shader retains the original bounded footprint, avoiding an unbounded projection near the eye plane.

### Measurements and limits

[Full numerical results](projection.txt) and [Metal check](projection-m1-pro.txt). The three pinned external graphics fixtures each supply 2,048 visible centres in each of two views. We interpret scales as log values and quaternions as scalar-first, then reuse the viewer's three cutoff and padding pairs. A seeded sampler draws 256 points per splat from the union's bounding rectangle. The score is mean per-splat absolute weight error normalized by summed reference weight. This tests truncated Gaussian weights. It does not measure final color, alpha compositing or frame rate.

| Close view at 2.60 sigma | Capped affine | Uncapped affine | Per-ray | Total quad area vs original |
|---|---:|---:|---:|---:|
| Cat | 3.993% | 2.222% | <0.001% | 1.262× |
| Scarf | 0.943% | 0.791% | <0.001% | 1.184× |
| Backpack | 0.675% | 0.673% | <0.001% | 1.004× |

The analytic test uses double precision for the basis and single precision for the correction. The Metal test extracts the HLSL axis, bounds and UV helpers and independently reconstructs the basis from the supplied projected covariance in single precision. It probes 128 eligible ellipsoids per row. Of 622,592 probes, zero changed the cutoff decision versus the direct 3D calculation. This does not exercise Unity interpolation or the complete vertex stage. In a separate synthetic sweep of 512 tilted ellipsoids, 73 hit the fallback. Overall corrected error there was 14.05%, and eligible projected quad area was 14.42× baseline before viewport clipping. A small average area increase can conceal high overdraw on large splats. Profile close approaches before enabling by default.

### Reproduction

Use NumPy and Python 3, curl and a new temporary directory. The external benchmark downloads its pinned fixtures. Reuse an existing fixture directory by skipping the external step. The GPU check needs Metal and Swift. The optional glslang check compiles both HLSL variants and both original compute entries to SPIR-V with stand-ins for Unity transforms and uniforms. It cannot validate URP bindings or Unity shader import.

```sh
work=$(mktemp -d)
python3 benchmarks/viewer/graphics_fixtures.py "$work"
python3 benchmarks/viewer/projection.py "$work" --metal-input "$work/uv"
swiftc -O benchmarks/viewer/projection.swift -o "$work/project"
"$work/project" "$work/uv"
python3 benchmarks/viewer/check_shaders.py
```

The three external test inputs are [CC0 graphics fixtures](https://github.com/raymondyfei/SharedTestModels/tree/92aec9410cd3cbc661d4c4e3c5e8c78157357988). Downloads total about 200 MB.
