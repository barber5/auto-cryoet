# Slices without a full volume allocation

The three 96×96 views share the same centre. For each visible Z plane one contiguous strip contains the column for YZ and the row for XZ. The central strip also contains XY. `SliceVolume.cs` reads up to 96 strips per selection, reuses one strip and three output planes, and closes the file on dataset switch or destruction. The explorer also reuses its three color arrays, avoiding 110,592 bytes of pixel payload allocation per selection. Missing or incorrectly sized raw files disable slices. Keep the exported file available while viewing.

From the repository root with .NET 8 and Python 3, run the following. The pixel check needs baseline commit `4b0a3bf` in local Git history.

```sh
dotnet run -c Release --project benchmarks/viewer/Slices.csproj
python3 benchmarks/viewer/check_pixels.py
```

[Recorded M1 Pro run](slices-m1-pro.txt). Each input is seeded random bytes written locally just before benchmarking. This is a warm file test. There are 4 initial checks including opposite corners and the centre, then 51 random selections with rotated method order. Full and mapped variants use a direct coordinate lookup for each pixel. The mapped baseline uses .NET ReadByte, without unsafe pointers. All three output byte arrays must agree at every selection. A separate harness extracts both versions of the explorer methods, substitutes integer voxel centres and minimal Unity value and texture stubs, and checks 4,147,200 RGBA pixels across 150 selections, including padding and crosshairs.

| Generated volume | Full / strip managed bytes at open | Full median ms | Mapped median ms | Strip median / p95 ms |
|---|---:|---:|---:|---:|
| 224×224×144 (exporter default) | 7,225,432 / 49,552 | 0.132 | 0.356 | 0.117 / 0.205 |
| 512³ | 134,218,024 / 77,200 | 0.336 | 0.552 | 0.389 / 0.974 |

Allocation figures count current-thread managed allocations during construction only. They exclude file cache, lazy stream buffers, UI arrays, GPU memory and process overhead. The full array wins on tiny volumes and often on repeated access. Mapping via ReadByte was slower than strips at both larger sizes. The strip reader trades extra I/O for bounded managed storage that scales with width. At 512³ a central selection requests 4.5 MiB. Cold files, remote storage and very wide volumes could stall the UI. These measurements exclude color conversion and Unity texture upload. Check cold-file latency in a player before extending this to continuous scrubbing.
