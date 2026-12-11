#!/usr/bin/env python3
import requests
GQL = "https://graphql.cryoetdataportal.czscience.com/graphql"
def gql(q):
    r = requests.post(GQL, json={"query": q}, timeout=30)
    r.raise_for_status()
    return r.json()

targets = [
    (10455, "25aug25a_Position_101"),
    (10301, "27042022_BrnoKrios_Arctis_grid9_hGIS_Position_7"),
    (10007, "ay18112021_gridX_lamella6_pos1"),
    (10301, "06042022_BrnoKrios_Arctis_grid7_Position_29"),
    (10301, "01122021_BrnoKrios_arctis_lam1_pos4"),
]
for did, rname in targets:
    res = gql(f"""
    {{
      runs(where: {{ datasetId: {{ _eq: {did} }}, name: {{ _eq: "{rname}" }} }}) {{
        name
        tiltseries {{
          edges {{
            node {{
              pixelSpacing sizeZ sizeY sizeX totalFlux tiltMin tiltMax httpsOmezarrDir httpsMrcFile
            }}
          }}
        }}
        alignments {{
          edges {{ node {{ httpsAlignmentMetadata alignmentType isPortalStandard }} }}
        }}
      }}
    }}
    """)
    if "errors" in res:
        print("ERR:", res["errors"][:2]); break
    d = res["data"]["runs"][0]
    ts = d["tiltseries"]["edges"][0]["node"]
    alns = [e["node"] for e in d["alignments"]["edges"]]
    # Check tiltseries_metadata.json on S3 right beside the zarr!
    zdir = ts["httpsOmezarrDir"]
    meta_url = zdir.rsplit("/", 1)[0] + "/tiltseries_metadata.json"
    rm = requests.get(meta_url, timeout=10)
    has_defocus = False
    if rm.status_code == 200:
        psp = rm.json().get("per_section_parameter", [])
        if psp:
            has_defocus = psp[0].get("major_defocus") is not None
    # Check if ctfphaseflip / per-tilt defocus txt exists in Alignments folder
    aln_url = alns[0]["httpsAlignmentMetadata"] if alns else ""
    print(f"DS {did} | {rname}")
    print(f"  {ts['pixelSpacing']} Å/px | {ts['sizeZ']}x{ts['sizeY']}x{ts['sizeX']} | tilt=[{ts['tiltMin']}, {ts['tiltMax']}] | flux={ts['totalFlux']:.1f} e-/Å² | meta_defocus={has_defocus}")
    print(f"  aln ({len(alns)}): {[(a['alignmentType'], a['isPortalStandard']) for a in alns]} | {aln_url}")
