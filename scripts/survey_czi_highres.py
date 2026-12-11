#!/usr/bin/env python3
"""Survey top high-res raw tilt-series datasets on CZI CryoET Data Portal via GraphQL v2 root queries."""
import requests

GQL = "https://graphql.cryoetdataportal.czscience.com/graphql"

def gql(query: str):
    r = requests.post(GQL, json={"query": query}, timeout=60)
    r.raise_for_status()
    d = r.json()
    if "errors" in d:
        raise RuntimeError(d["errors"][:3])
    return d["data"]

# Query root tiltseries with pixelSpacing <= 2.2 Å/px & sizeZ >= 30
ts_list = gql("""
{
  tiltseries(
    where: { pixelSpacing: { _lte: 2.2 }, sizeZ: { _gte: 30 } }
    limitOffset: { limit: 1000 }
  ) {
    pixelSpacing sizeX sizeY sizeZ tiltSeriesQuality totalFlux relatedEmpiarEntry
    httpsOmezarrDir
    run {
      id name
      dataset { id title organismName }
    }
  }
}
""")["tiltseries"]

# Group by dataset id
by_ds = {}
for t in ts_list:
    run = t["run"]
    ds = run["dataset"]
    did = ds["id"]
    rec = by_ds.setdefault(did, {
        "id": did, "title": ds["title"], "org": ds["organismName"],
        "pixel": t["pixelSpacing"], "shape": (t["sizeZ"], t["sizeY"], t["sizeX"]),
        "q_max": t["tiltSeriesQuality"] or 0, "empiar": t["relatedEmpiarEntry"] or "-",
        "runs": [],
    })
    rec["runs"].append((run["id"], run["name"], t["tiltSeriesQuality"] or 0, t["sizeZ"], t["httpsOmezarrDir"]))
    if (t["tiltSeriesQuality"] or 0) > rec["q_max"]:
        rec["q_max"] = t["tiltSeriesQuality"] or 0

print(f"Found {len(ts_list)} high-res tiltseries across {len(by_ds)} datasets (<= 2.2 Å/px, >= 30 tilts):\n")

# Now fetch annotations for these datasets in one clean root query!
ds_ids = list(by_ds.keys())
anns = gql(f"""
{{
  annotations(
    where: {{
      run: {{ datasetId: {{ _in: {ds_ids} }} }}
      objectCount: {{ _gte: 20 }}
    }}
    limitOffset: {{ limit: 2000 }}
  ) {{
    objectName objectCount methodType annotationMethod
    run {{ id name datasetId }}
    annotationShapes {{ edges {{ node {{ shapeType }} }} }}
  }}
}}
""")["annotations"]

ann_by_ds = {}
ann_10301_runs = {}
for a in anns:
    did = a["run"]["datasetId"]
    rname = a["run"]["name"]
    cnt = a["objectCount"] or 0
    edges = (a.get("annotationShapes") or {}).get("edges") or []
    sh = edges[0]["node"]["shapeType"] if edges else "?"
    key = (a["objectName"], sh)
    ann_by_ds.setdefault(did, {})[key] = ann_by_ds.get(did, {}).get(key, 0) + cnt
    if did == 10301 and sh == "OrientedPoint":
        ann_10301_runs.setdefault(rname, []).append((a["objectName"], cnt))

for rec in sorted(by_ds.values(), key=lambda r: (r["pixel"], -len(r["runs"]))):
    did = rec["id"]
    a_dict = ann_by_ds.get(did, {})
    top_a = sorted(a_dict.items(), key=lambda x: -x[1])[:5]
    if not top_a:
        continue
    sz, sy, sx = rec["shape"]
    print(f"Dataset {did:5d} | {rec['pixel']:4.2f} Å/px | {sz}x{sy}x{sx} | {len(rec['runs']):3d} runs | Qmax={rec['q_max']} | {rec['empiar']:12s} | {rec['org']}")
    print(f"   Title: {rec['title']}")
    print(f"   Total picks: {[(f'{k[0]} [{k[1]}]', v) for k, v in top_a]}")

print("\n=== Top Runs Inside CZI 10301 (1.96 Å/px) by OrientedPoint Count ===")
ranked = sorted(ann_10301_runs.items(), key=lambda kv: -sum(c for _, c in kv[1]))
for rname, items in ranked[:12]:
    print(f"  {rname:40s} | total={sum(c for _,c in items):4d} | {sorted(items, key=lambda x:-x[1])[:4]}")
