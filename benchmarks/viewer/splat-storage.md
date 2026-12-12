# Lossless storage for graphics records

The viewer reads the original v0.7 files in 4,096-record blocks. For storage-constrained installations it can also read optional CSZ1 files. Pack a copy with Python 3.10+.

```sh
python3 scripts/pack_splats.py exports/cell_10301_splats.bin exports/cell_10301_splats.csz
```

In a **viewer copy** of the manifest, set `files.splat_bin` to `cell_10301_splats.csz` and include this file in the same StreamingAssets directory. Preserve `metrics.num_splats`. Keep original exports for other tools. The packer refuses to overwrite an existing output. The loader verifies the record count, block sizes and SHA-256 of the restored bytes before replacing the current dataset. This validates transport integrity, not file provenance. Use trusted local exports.

### Discovery and controls

[Search results](layouts.txt). Adjacent axis exchanges and three predictors give 93 programs and 18 unique combinations. The candidate axes are record, float field and byte. Rotation moves the float sign bit into bit zero, placing the exponent in one byte without floating-point arithmetic. The XOR predictor uses the following record, with zero after the final record. The search uses greedy portfolio selection to minimize aggregate compressed size. All methods use identical training blocks. No language model generated these transforms.

Two layouts selected by marginal savings used 793,491 training bytes versus 811,115 for the top two independent choices. The third reduced this to 790,855. A fourth had zero marginal gain. On held-out synthetic duplicate runs the second layout reduced 63,712 to 44,967 bytes. The XOR alternative reduced the smooth case from 4,384 to 2,654. All three large structured synthetic scenes chose the same first layout throughout. The evidence for adaptation depends on workload diversity.

CSZ1 stores a 40-byte header and five bytes per block. Each block contains raw data or the smallest raw DEFLATE stream across three rearrangements. Arbitrary noise expands by the framing overhead. [Codec results](codec-m1-pro.txt) include whole-stream Brotli, xz and Zstandard controls. Rotated Zstandard produced smaller files on all three large structured scenes. The C# reader uses built-in DEFLATE to avoid a native Unity plug-in. Expect longer cold starts. Even warm, the generated 64,150-record scene took about 24 ms to decode versus 1.5 ms for raw. These figures exclude GPU upload. The checked-in coordinate example uses constant marker attributes, which exaggerate compressibility.

Run with Python 3.11+, .NET 8 and the zstd, brotli and xz CLIs. The cross-language check uses the explorer's actual record declaration with System.Numerics vectors. It verifies every byte, including a mixed five-block file and a short final block, and exercises nine malformed inputs. Additional local 96-byte buffers can be supplied as positional arguments.

```sh
python3 benchmarks/viewer/layouts.py
python3 benchmarks/viewer/check_codec.py
python3 benchmarks/viewer/external.py
```

### Independent test after freezing the layouts

[Results](external.txt) use three [CC0 graphics fixtures](https://github.com/raymondyfei/SharedTestModels/tree/92aec9410cd3cbc661d4c4e3c5e8c78157357988) from a separate repository. The external check downloads about 200 MB via curl and verifies SHA-256. It selects the first 65,536 rows from each float32 file, preserving the bytes of XYZ, opacity, three scales, four rotations, three DC channels and ten further coefficients. These 24 fields are compression test inputs only. They do **not** have the semantics of Unity CryoSplat records. The backpack PLY appends camera metadata after its vertices. The loader accounts for those extra scalar elements. For independent C# replay, pass an empty scratch directory to external.py and then supply its .bin files to check_codec.py.

| Asset | Unmodified Zstd 9 | Field byte shuffle + Zstd 9 | Fixed layout + DEFLATE | Adaptive CSZ1 |
|---|---:|---:|---:|---:|
| Cat | 2,718,280 | 1,989,744 | 2,115,269 | 2,078,811 |
| Scarf | 3,510,219 | 2,743,534 | 2,846,606 | 2,846,606 |
| Backpack | 3,495,313 | 2,759,014 | 2,871,543 | 2,871,543 |

Each raw fixture is 6,291,456 bytes. The fixed and adaptive DEFLATE columns share the same block boundaries and framing. The Zstandard controls use whole streams with no viewer metadata. The C# reader restored all three byte sequences exactly. The adaptive layout saved 1.72% relative to fixed on the cat and nothing on the other two. Field byte shuffle plus Zstandard beat CSZ1 on all three. The largest benefit came from rearranging the data before compression. Use the simpler shuffled Zstandard control for future archive comparisons. Keep CSZ1 optional for direct reading without a native codec. These tests cannot establish storage savings on exported microscopy scenes.
