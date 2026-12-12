# Overlay material lifetime

The explorer owns and reuses two material slots per palette and display mode. Turning overlays off preserves the cache. Changing datasets releases line materials. Destroying the explorer releases marker materials. Template assets remain owned by Unity. This assumes templates and palette colors stay fixed for the explorer lifetime.

Run `python3 benchmarks/viewer/check_materials.py` with .NET 8 and baseline commit 4b0a3bf in local history. The harness extracts both overlay loops and models two renderers per point using the two checked-in annotation counts. Across 100 mode switches, all 251,200 assignments matched for tint, emission, smoothness, template and instancing. Material constructions fell from 400 to 8, with 8 releases. These are counts from test doubles. Native allocations and GPU timing still require Unity profiling.
