# CryoSplat offline explorer

Build one self-contained HTML file from the repository root with Python 3.10+.

```sh
python3 viewer/build.py cryosplat.html
```

Open **cryosplat.html** in a browser. No server, Python packages, Unity installation or external requests are required for viewing. The builder refuses to overwrite an existing file. Choose a new output name when rebuilding.

## What the viewer displays

The default view embeds only the 1,256 point locations from the two checked-in CZI 10301 annotation files. Circles and diamonds distinguish the two classes. They do not encode physical size, orientation, density or certainty. Coordinates retain the source values and line numbers. The enclosing box is the extent of the points, not the boundary of a tomogram.

Drag to rotate or focus the plot and press the arrow keys. Choose XY, XZ or YZ for an orthographic view. Click a marker to inspect it. Previous and Next visit the filtered list in source order, including coincident points. Moving the Z center from the full range starts a 20% slab. Set thickness to All to remove the depth filter. Fit resets the camera.

## Existing v0.7 exports

Choose **Open files** and select the manifest JSON and its matching unsigned 8-bit raw volume together. The manifest must specify the raw filename and the Z,Y,X shape. The loader checks the name and exact byte length, not the content identity. Keep matching files together. A failed import leaves the last successful dataset visible and reports the error.

Imported data replaces the sample. Only locations from the manifest's own ground_truth_picks are shown, using subvol_vox in X,Y,Z order. The crop box runs from zero to dimension minus one. The slice cursor starts at the crop center. Picking a marker snaps the cursor to its nearest voxel. Clicking a slice or using a voxel slider moves the cursor independently of the marker selection. Dashed lines locate the cursor. Slab and class filters affect markers only.

The three 96 × 96 views show the exported bytes directly in grayscale, with positive vertical axes pointing up. Gold ticks surround the center without covering it. Blue padding is outside the crop. At most 96 strips of up to 96 rows each are requested per selection. Large dimensions, remote files and rapid changes can increase latency. The reader ignores superseded results. The current limits are a 16 MiB JSON manifest and 65,536 voxels per dimension. The explorer does not render splat binaries or modify the inputs.

## Browser regression check

The optional test uses Node 22, Chrome and playwright-core. Use a temporary folder for the browser test dependencies.

```sh
testdir=$(mktemp -d)
npm install --prefix "$testdir" --ignore-scripts --no-audit --no-fund playwright-core@1.66.0
python3 viewer/build.py "$testdir/map.html"
NODE_PATH="$testdir/node_modules" node viewer/check.cjs "$testdir/map.html"
```

The test loads the bundled points, checks class and depth controls, then compares 221,184 RGBA pixels across eight positions on a synthetic asymmetric volume, including corners and rapid reselection. It also checks missing markers, a filename mismatch, a truncated file, slice recentering, keyboard navigation, reset, narrow viewport width and absence of external requests. Tested in headless Chrome on macOS. Other browsers and native exported volumes remain unverified.

## Displaying a local MRC volume

Select **Open files** and choose one uncompressed .mrc or .map file. This view uses zero-based file indices. It never overlays the bundled point set. The display uses equal lengths per index step, without physical aspect correction for anisotropic spacing. No resampling, coordinate registration or alignment is performed.

The three sheets intersect at the cursor. Drag to rotate, use the XY, XZ and YZ buttons to look straight at a slice, or select **Locator** to see where the cursor lies in the full volume. The lower views and XYZ sliders move the cursor. The file is read in strips. Rotation and contrast adjustments reuse the same pixels.

The [MRC2014](https://www.ccpem.ac.uk/mrc-format/mrc2014/) reader accepts a single EM volume (ISPG 1), standard XYZ storage, MAP signature, recognized little- or big-endian machine stamps, and scalar modes 0, 1, 2 and 6. It skips the declared extended header, checks the exact file length and rejects unsupported layouts. Display defaults use the header mean ± three RMS deviations, then the header range, then the finite range of the first view if needed. The center readout reports the original value. Magenta indicates non-finite samples.

### Verification

Using the same test environment as above, run:

```sh
NODE_PATH="$testdir/node_modules" node viewer/check_mrc.cjs "$testdir/map.html"
```

Optionally append the path to a standard little-endian float32 MRC with valid mean and RMS and at least 96 samples per dimension. This compares browser output at the center with independent positional reads from Node. A fourth argument after the volume path saves a browser screenshot.

The test covers both byte orders for all four scalar modes, extended headers, manual range changes, non-finite data and eight malformed or unsupported inputs. The existing raw-volume test remains separate.

The public-data check used the existing CZI CryoET Data Portal [dataset 10301](https://cryoetdataportal.czscience.com/datasets/10301), run 01122021_BrnoKrios_arctis_lam1_pos4, tomogram 100 at 7.840 Å per voxel. The source shape is 1024 × 1024 × 512, mode 2. To avoid a full download the test used a sparse local fixture with the original header and only the 96 center strips needed by this test, at their original offsets. It is not a navigable substitute for the full dataset. At XYZ (512, 512, 256), all 27,648 displayed RGBA pixels matched. Instrumented file slices requested 37,749,760 bytes including the header out of 2,147,484,672. This measures application requests, not OS disk traffic or peak memory. No volume data is distributed with the viewer.

### Local navigation benchmark

The viewer retains a packed window of up to 160 × 96 × 96 original samples per open volume. This costs up to 5.625 MiB for float32. A new window may coexist with the previous one during moves. This bound excludes pending requests, file strips, display buffers and browser overhead. X has 32 spare columns on each side when away from edges. Moving beyond that band reloads strips. Y changes copy overlapping rows and one-step updates read up to eight new rows concurrently across sections. Z changes reuse whole sections. A superseded read cannot publish a window.

Run the test with the current HTML alone, or supply the pre-cache viewer as a second input for comparison. To build that version from the original MRC reader commit in a clone containing its history:

```sh
mkdir "$testdir/before"
git archive 80421f37 | tar -x -C "$testdir/before"
python3 "$testdir/before/viewer/build.py" "$testdir/before.html"
NODE_PATH="$testdir/node_modules" node viewer/check_navigation.cjs "$testdir/map.html" "$testdir/before.html"
```

The test generates a local 384 × 128 × 128 float32 file, starts at its center, steps forward eight times and back eight times per axis, then exercises cache boundaries, jumps and corners. It checks every displayed pixel against the coordinate formula after each of 58 moves. One run in headless Chrome on macOS gave the following results for interior steps.

| Axis | File.slice calls per step, before → after | Requested bytes per step, before → after | Median ms, before → after |
| --- | ---: | ---: | ---: |
| X | 96 → 0 | 14,155,776 → 0 | 52.90 → 1.70 |
| Y | 96 → 96 | 14,155,776 → 147,456 | 42.80 → 22.70 |
| Z | 96 → 1 | 14,155,776 → 147,456 | 44.95 → 2.30 |

Times measure input dispatch through the updated readout after canvas drawing. They exclude screen presentation and pixel verification. File requests are deterministic, while elapsed times depend on browser scheduling and OS caching. An earlier serial version still took 33.25 ms on Y versus 37.85 ms before caching in that run. Reducing bytes alone left the overhead of 96 sequential requests. Batching those requests improved Y latency while keeping full-strip reads sequential.
