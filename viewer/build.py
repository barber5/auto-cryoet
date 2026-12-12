"""Build a self-contained, offline CryoSplat viewer with the checked-in point layers."""
from pathlib import Path
import argparse
import json
import math

HERE = Path(__file__).resolve().parent
LAYERS = {
    "cytosolic_ribosome": "Cytosolic ribosome",
    "mitochondrial_proton_transporting_atp_synthase_complex": "ATP synthase complex",
}

def read_layers():
    root = HERE.parent / "data/czi_10301/annotations"
    points = []
    for name, label in LAYERS.items():
        path = root / (name + "-1.0_orientedpoint.ndjson")
        for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
            item = json.loads(line)
            xyz = [item["location"][axis] for axis in "xyz"]
            if item["type"] != "orientedPoint" or not all(math.isfinite(x) for x in xyz):
                raise ValueError(f"Invalid point in {path.name} at line {number}")
            points.append([label, number, *xyz])
    return points

def build(destination):
    points = read_layers()
    data = json.dumps(points, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = (HERE / "index.template.html").read_text(encoding="utf8")
    template = template.replace("/*MRC*/", (HERE / "mrc.js").read_text(encoding="utf8"))
    assert template.count("/*POINTS*/") == 1
    with destination.open("x", encoding="utf8") as output:
        output.write(template.replace("/*POINTS*/", data))
    print(f"Wrote {len(points)} points to {destination}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
