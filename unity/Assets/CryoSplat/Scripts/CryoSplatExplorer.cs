using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.InputSystem;

namespace CryoSplat
{
    [StructLayout(LayoutKind.Sequential)]
    public struct SplatGPU
    {
        public Vector3 pos;
        public float amp;
        public Vector3 scale;
        public float scalarDensity;
        public Vector4 rot;
        public float planarity;
        public float linearity;
        public float sphericity;
        public float classId;
        public Vector3 normal;
        public float gradMag;
        public float ao;
        public float coherence;
        public float curvature;
        public float reserved;
    }

    [Serializable]
    public class CryoSplatManifest
    {
        public string schema;
        public string prefix;
        public int source_dataset_id;
        public string source_dataset_title;
        public string run_name;
        public string tomogram_name;
        public string mrc_file;
        public int[] full_shape_zyx;
        public int[] crop_origin_zyx;
        public int[] subvol_shape_zyx;
        public float voxel_spacing_angstrom;
        public float nm_per_voxel;
        public float unity_units_per_nm;
        public float[] unity_bounds_xyz;
        public bool inverted_contrast;
        public bool has_membrane_mask;
        public MetricsInfo metrics;
        public ClassInfo[] classes;
        public GroundTruthPick[] ground_truth_picks;
        public FileRefs files;
        public SpecimenContext specimen_context;
        public DarkMatterCandidate[] dark_matter_candidates;
    }

    [Serializable]
    public class SpecimenContext
    {
        public string short_title;
        public string organism;
        public string tissue_type;
        public string preparation;
        public string what_you_see;
        public LegendItem[] legend;
    }

    [Serializable]
    public class LegendItem
    {
        public string name;
        public string detail;
        public float[] color;
        public int count;
    }

    [Serializable]
    public class DarkMatterCandidate
    {
        public string id;
        public float score;
        public string consensus;
        public float companion_density;
        public float z_xy_ratio;
        public float[] unity_pos;
        public float[] subvol_vox;
        public float[] orig_angstrom;
        public float diameter_nm;
        public float volume_nm3;
        public float peak_density;
        public float mean_density;
        public float membrane_dist_nm;
        public string compartment_clue;
        public string hypotheses;
    }

    [Serializable]
    public class FileRefs
    {
        public string splat_bin;
        public string splat_ply;
        public string volume_raw_u8;
    }

    [Serializable]
    public class MetricsInfo
    {
        public float init_psnr_db;
        public float final_psnr_db;
        public float final_mse;
        public float pearson_r;
        public int num_splats;
        public string device;
    }

    [Serializable]
    public class ClassInfo
    {
        public int id;
        public string name;
        public float[] color;
        public float radius_nm;
    }

    [Serializable]
    public class GroundTruthPick
    {
        public int class_id;
        public string class_name;
        public float[] unity_pos;
        public float[] unity_rot;
        public float[] subvol_vox;
        public float[] orig_vox;
        public float[] orig_angstrom;
    }

    [Serializable]
    public class CitizenPick
    {
        public string className;
        public Vector3 unityPos;
        public Vector3 origAngstrom;
        public float density;
        public float planarity;
        public float linearity;
        public float sphericity;
        public GameObject markerObj;
    }

    /// <summary>
    /// CryoSplat v0.3 — Volumetric 3D Gaussian Splatting Dark Matter Hunter:
    ///   - Full Specimen & Tissue Context Card + Color-Swatched Biological Legend
    ///   - All 436 annotated real Blender PDB complexes rendered with GPU instancing (zero cap, zero spheres!)
    ///   - Dark Matter Mode [6] + [U] Next Unannotated Mystery Complex Hunter with membrane proximity & hypotheses
    ///   - Live 3-plane orthogonal XY/XZ/YZ Cryo-ET slicing, MedGemma 2 bridge, and CZI Copick JSON export
    /// </summary>
    public class CryoSplatExplorer : MonoBehaviour
    {
        [Header("Core Assets")]
        public Shader splatShader;
        public ComputeShader sortCompute;
        public Material moleculeLitTemplate;
        public Material moleculeGhostTemplate;
        public Material lineUnlitTemplate;

        [Header("Transfer Function & Volumetric Shading")]
        [Range(0.05f, 4.0f)] public float opacityGain = 1.25f;
        [Range(0.25f, 3.0f)] public float scaleMultiplier = 0.92f;
        [Range(0.0f, 0.95f)] public float densityMin = 0.24f;
        [Range(0.05f, 1.0f)] public float densityMax = 1.0f;
        [Range(0.3f, 3.0f)] public float densityGamma = 1.15f;
        [Range(0.0f, 1.0f)] public float shadingStrength = 0.92f;
        [Range(0.0f, 1.5f)] public float aoStrength = 1.05f;
        [Range(0.0f, 1.0f)] public float depthCue = 0.45f;
        [Range(0.0f, 0.85f)] public float coherenceMin = 0.34f;
        public int renderStyle = 0; // 0:Sculpted AO (ChimeraX), 1:Translucent Glass, 2:Legacy Soft Cloud
        public bool useR2Radiative = true;
        public int colorMode = 4; // 0:CryoIce, 1:Morphology, 2:Magma, 3:Viridis, 4:BioClasses, 5:DarkMatter

        [Header("3D Clipping Slab (Normalized 0..1)")]
        public bool enableZSlab = false;
        [Range(0f, 1f)] public float slabCenterZ = 0.5f;
        [Range(0.05f, 1f)] public float slabThicknessZ = 0.35f;

        [Header("Overlays")]
        public int pdbOverlayMode = 1; // 0=Pure 3DGS, 1=X-Ray Glass PDB, 2=Solid PDB
        public bool showDarkMatterBeacons = true;
        public bool showBoundingBox = true;

        [Header("MedGemma 2 Local Bridge")]
        public string bridgeBaseUrl = "http://127.0.0.1:8765";

        private static readonly string[] ColorModeNames = { "1 Cryo Ice", "2 Morphology", "3 Magma", "4 Viridis", "5 Bio Classes", "6 Dark Matter" };
        private static readonly string[] OverlayModeNames = { "Pure 3DGS", "X-Ray PDB", "Solid PDB" };
        private static readonly string[] RenderStyleNames = { "Sculpted AO", "Glass AO", "Legacy Soft" };
        private static readonly string[] PickableClasses =
        {
            "mitoribosome-55s",
            "respirasome-supercomplex",
            "micos-cristae-junction",
            "pyruvate-dehydrogenase",
            "proteasome-26s",
            "cytosolic-ribosome",
            "atp-synthase",
            "unknown-dark-matter"
        };

        private readonly List<string> _availablePrefixes = new List<string>();
        private readonly List<string> _availableLabels = new List<string>();
        private int _activeDatasetIdx = 0;

        private CryoSplatManifest _manifest;
        private SplatGPU[] _splatsCpu;
        private byte[] _rawVolumeU8;
        private int _volZ, _volY, _volX;
        private Vector3 _halfBounds = new Vector3(11.2f, 11.2f, 7.2f);

        private ComputeBuffer _splatBuffer;
        private ComputeBuffer _sortBuffer;
        private Material _splatMat;
        private int _splatCount;
        private int _sortCount;
        private int _kernelDepths;
        private int _kernelBitonic;

        private Vector3 _lastSortCamPos;
        private Vector3 _lastSortCamFwd;
        private bool _forceSort = true;
        private int _framesSinceSort = 99;

        private Camera _cam;
        private Vector3 _orbitTarget = Vector3.zero;
        private float _orbitDist = 28f;
        private float _orbitYaw = 34f;
        private float _orbitPitch = 18f;
        private int _tourIndex = -1;
        private int _darkMatterIndex = -1;

        // All 7 real Blender PDB prefabs + shared instanced materials per class/mode
        private readonly Dictionary<string, GameObject> _pdbPrefabs = new Dictionary<string, GameObject>();
        private Transform _gtRoot;
        private Transform _dmRoot;
        // The WBP and raw views can share a source ID while having different crops.
        // Preserve only the user-created markers per view, never its volume or GPU buffers.
        private sealed class AnnotationLayer
        {
            public Transform root;
            public readonly List<CitizenPick> picks = new List<CitizenPick>();
            public string status = "";
        }
        private readonly Dictionary<string, AnnotationLayer> _annotationLayers = new Dictionary<string, AnnotationLayer>();
        private AnnotationLayer _activeLayer = new AnnotationLayer();
        private int _selectionVersion;
        private Transform _citizenRoot => _activeLayer.root;
        private List<CitizenPick> _citizenPicks => _activeLayer.picks;
        private string _exportStatus { get => _activeLayer.status; set => _activeLayer.status = value; }

        private void ActivateAnnotations(string prefix)
        {
            if (_citizenRoot != null) _citizenRoot.gameObject.SetActive(false);
            if (!_annotationLayers.TryGetValue(prefix, out _activeLayer))
            {
                _activeLayer = new AnnotationLayer();
                _activeLayer.root = new GameObject("CitizenScience_Picks_" + prefix).transform;
                _activeLayer.root.SetParent(transform, false);
                _annotationLayers.Add(prefix, _activeLayer);
            }
            _citizenRoot.gameObject.SetActive(true);
            CloseSelection();
        }

        private void CloseSelection()
        {
            _selectionVersion++;
            _hasSelection = false;
            _selDarkMatter = null;
            _medGemmaResponse = "";
        }

        private LineRenderer _bboxLine;
        private int _appliedOverlayMode = -1;

        // Citizen-science selection & live 2D orthogonal slices
        private bool _hasSelection;
        private Vector3 _selectedUnityPos;
        private Vector3 _selectedOrigAngstrom;
        private float _selDensity, _selPlanarity, _selLinearity, _selSphericity, _selEstDiamNm;
        private string _selNearestGt = "";
        private DarkMatterCandidate _selDarkMatter;
        private int _activePickClassIdx = 0;

        private Texture2D _sliceXY, _sliceXZ, _sliceYZ;
        private const int SliceCropSize = 96;

        private string _bridgeStatus = "Connecting to local MLX MedGemma 2 (127.0.0.1:8765)...";
        private string _medGemmaResponse = "Press [U] to hunt cross-validated Dark Matter complexes, or Shift+Click any 3D structure to inspect live XY/XZ/YZ slices!";
        private bool _isQueryingBridge;
        private string _nliPrompt = "Switch to Hybrid CTF-3DGS, Magma mode, hide PDBs, and focus DM-01";
        private string _nliStatus = "Type a natural-language scene command (powered by local MLX MedGemma 2 E4B)";
        private bool _isSteeringNli;
        private bool _isTypingNli;
        private bool _showHud = true;
        private bool _showLegend = true;
        private Vector2 _leftScroll;
        private Vector2 _rightScroll;

        // Direct loopback HttpClient with UseProxy=false so macOS/shell proxy env vars never block 127.0.0.1!
        private static readonly HttpClient LocalHttp = new HttpClient(new HttpClientHandler { UseProxy = false, Proxy = null })
        {
            Timeout = TimeSpan.FromSeconds(120)
        };

        private GUIStyle _panelStyle, _cardStyle, _headerStyle, _subHeaderStyle, _labelStyle, _smallStyle, _buttonStyle, _activeBtnStyle, _amberBtnStyle;
        private Texture2D _darkTex, _cardTex, _btnTex, _activeBtnTex, _amberBtnTex, _whiteTex;

        void Start()
        {
            _cam = Camera.main;
            if (_cam == null)
            {
                var go = new GameObject("Main Camera");
                _cam = go.AddComponent<Camera>();
                go.tag = "MainCamera";
            }
            _cam.backgroundColor = new Color(0.018f, 0.028f, 0.052f, 1f);
            _cam.clearFlags = CameraClearFlags.SolidColor;
            _cam.nearClipPlane = 0.05f;
            _cam.farClipPlane = 500f;

            if (splatShader == null) splatShader = Shader.Find("CryoSplat/VolumetricGaussian");

            LoadAllBlenderMoleculePrefabs();
            DiscoverDatasets();

            if (_availablePrefixes.Count > 0) LoadDataset(_activeDatasetIdx);
            StartCoroutine(ProbeBridgeHealth());
        }

        void OnDestroy()
        {
            ReleaseBuffers();
            foreach (var layer in _annotationLayers.Values)
                if (layer.root != null) Destroy(layer.root.gameObject);
            if (_splatMat != null) Destroy(_splatMat);
            if (_sliceXY != null) Destroy(_sliceXY);
            if (_sliceXZ != null) Destroy(_sliceXZ);
            if (_sliceYZ != null) Destroy(_sliceYZ);
            if (_darkTex != null) Destroy(_darkTex);
            if (_cardTex != null) Destroy(_cardTex);
            if (_btnTex != null) Destroy(_btnTex);
            if (_activeBtnTex != null) Destroy(_activeBtnTex);
            if (_amberBtnTex != null) Destroy(_amberBtnTex);
            if (_whiteTex != null) Destroy(_whiteTex);
        }

        private void ReleaseBuffers()
        {
            _splatBuffer?.Release(); _splatBuffer = null;
            _sortBuffer?.Release(); _sortBuffer = null;
        }

        private void LoadAllBlenderMoleculePrefabs()
        {
            string[] keys = { "ribosome_80s", "apo_ferritin", "beta_galactosidase", "thyroglobulin", "beta_amylase", "pp7_vlp", "atp_synthase" };
            foreach (string k in keys)
            {
                var pf = Resources.Load<GameObject>($"Molecules/{k}");
                if (pf != null) _pdbPrefabs[k] = pf;
            }
            Debug.Log($"[CryoSplat] Loaded {_pdbPrefabs.Count}/7 real Blender PDB macromolecule meshes (zero placeholder spheres)");
        }

        private void DiscoverDatasets()
        {
            _availablePrefixes.Clear();
            _availableLabels.Clear();
            string baseDir = Path.Combine(Application.streamingAssetsPath, "CryoSplat");
            if (!Directory.Exists(baseDir)) return;

            string[] preferredOrder = { "cell_10301", "rawtilt_10301", "lysate_10440" };
            foreach (string p in preferredOrder)
            {
                if (File.Exists(Path.Combine(baseDir, $"{p}_manifest.json")))
                {
                    _availablePrefixes.Add(p);
                    if (p == "cell_10301") _availableLabels.Add("WBP Cell");
                    else if (p == "rawtilt_10301") _availableLabels.Add("Hybrid CTF");
                    else _availableLabels.Add("Lysate 10440");
                }
            }
        }

        public void LoadDataset(int idx)
        {
            if (idx < 0 || idx >= _availablePrefixes.Count) return;
            int prevDatasetId = _manifest != null ? _manifest.source_dataset_id : -1;
            bool hadSelection = _hasSelection;
            Vector3 prevSelPos = _selectedUnityPos;

            _activeDatasetIdx = idx;
            string prefix = _availablePrefixes[idx];

            ReleaseBuffers();
            if (_gtRoot != null) Destroy(_gtRoot.gameObject);
            if (_dmRoot != null) Destroy(_dmRoot.gameObject);
            if (_bboxLine != null) Destroy(_bboxLine.gameObject);
            ActivateAnnotations(prefix);
            _tourIndex = -1;
            _darkMatterIndex = -1;

            string baseDir = Path.Combine(Application.streamingAssetsPath, "CryoSplat");
            _manifest = JsonUtility.FromJson<CryoSplatManifest>(File.ReadAllText(Path.Combine(baseDir, $"{prefix}_manifest.json")));

            string binFile = (_manifest.files != null && !string.IsNullOrEmpty(_manifest.files.splat_bin)) ? _manifest.files.splat_bin : $"{prefix}_splats.bin";
            string rawFile = (_manifest.files != null && !string.IsNullOrEmpty(_manifest.files.volume_raw_u8)) ? _manifest.files.volume_raw_u8 : $"{prefix}_vol.raw";

            _volZ = _manifest.subvol_shape_zyx[0];
            _volY = _manifest.subvol_shape_zyx[1];
            _volX = _manifest.subvol_shape_zyx[2];
            _halfBounds = new Vector3(_manifest.unity_bounds_xyz[0] * 0.5f, _manifest.unity_bounds_xyz[1] * 0.5f, _manifest.unity_bounds_xyz[2] * 0.5f);

            byte[] bytes = File.ReadAllBytes(Path.Combine(baseDir, binFile));
            int stride = Marshal.SizeOf<SplatGPU>();
            _splatCount = bytes.Length / stride;
            _splatsCpu = new SplatGPU[_splatCount];

            GCHandle handle = GCHandle.Alloc(_splatsCpu, GCHandleType.Pinned);
            try { Marshal.Copy(bytes, 0, handle.AddrOfPinnedObject(), _splatCount * stride); }
            finally { handle.Free(); }

            string volPath = Path.Combine(baseDir, rawFile);
            if (File.Exists(volPath)) _rawVolumeU8 = File.ReadAllBytes(volPath);

            _sortCount = 1;
            while (_sortCount < _splatCount) _sortCount <<= 1;

            _splatBuffer = new ComputeBuffer(_splatCount, stride);
            _splatBuffer.SetData(_splatsCpu);
            _sortBuffer = new ComputeBuffer(_sortCount, sizeof(float) + sizeof(uint));

            if (_splatMat == null) _splatMat = new Material(splatShader);
            _splatMat.SetBuffer("_Splats", _splatBuffer);
            _splatMat.SetBuffer("_SortBuffer", _sortBuffer);
            _splatMat.SetInt("_SplatCount", _splatCount);

            if (sortCompute != null)
            {
                _kernelDepths = sortCompute.FindKernel("CSComputeDepths");
                _kernelBitonic = sortCompute.FindKernel("CSBitonicSort");
            }

            if (_sliceXY == null)
            {
                _sliceXY = new Texture2D(SliceCropSize, SliceCropSize, TextureFormat.RGBA32, false) { filterMode = FilterMode.Bilinear };
                _sliceXZ = new Texture2D(SliceCropSize, SliceCropSize, TextureFormat.RGBA32, false) { filterMode = FilterMode.Bilinear };
                _sliceYZ = new Texture2D(SliceCropSize, SliceCropSize, TextureFormat.RGBA32, false) { filterMode = FilterMode.Bilinear };
            }

            bool sameSpecimen = prevDatasetId > 0 && _manifest != null && _manifest.source_dataset_id == prevDatasetId;
            if (!sameSpecimen)
            {
                densityMin = _manifest.has_membrane_mask ? 0.24f : 0.28f;
                scaleMultiplier = _manifest.has_membrane_mask ? 0.92f : 0.96f;
                _orbitTarget = Vector3.zero;
                _orbitDist = _halfBounds.magnitude * 1.95f;
            }
            _forceSort = true;

            SpawnAllGroundTruthOverlays();
            SpawnDarkMatterBeacons();
            CreateBoundingBoxVisual();
            UpdateCameraTransform();
            if (sameSpecimen && hadSelection)
                SelectPosition(prevSelPos, null);

            int dmCount = _manifest.dark_matter_candidates != null ? _manifest.dark_matter_candidates.Length : 0;
            int gtCount = _manifest.ground_truth_picks != null ? _manifest.ground_truth_picks.Length : 0;
            Debug.Log($"[CryoSplat] Loaded '{prefix}': {_splatCount:N0} splats, ALL {gtCount} annotated PDBs, {dmCount} Dark Matter candidates");
        }

        private GameObject ResolvePrefabAndPalette(string className, out string matKey, out Color colA, out Color colB)
        {
            string lower = (className ?? "").ToLowerInvariant();
            if (lower.Contains("ribosome"))
            {
                matKey = "ribosome"; colA = new Color(0.98f, 0.36f, 0.62f); colB = new Color(0.32f, 0.86f, 0.98f);
                return _pdbPrefabs.TryGetValue("ribosome_80s", out var g) ? g : null;
            }
            if (lower.Contains("atp") || lower.Contains("synthase"))
            {
                matKey = "atp"; colA = new Color(1.00f, 0.82f, 0.24f); colB = new Color(0.28f, 0.86f, 0.98f);
                return _pdbPrefabs.TryGetValue("atp_synthase", out var g) ? g : null;
            }
            if (lower.Contains("ferritin"))
            {
                matKey = "ferritin"; colA = new Color(0.22f, 0.94f, 0.78f); colB = new Color(0.14f, 0.72f, 0.68f);
                return _pdbPrefabs.TryGetValue("apo_ferritin", out var g) ? g : null;
            }
            if (lower.Contains("galactosidase"))
            {
                matKey = "betagal"; colA = new Color(1.00f, 0.76f, 0.22f); colB = new Color(0.92f, 0.50f, 0.16f);
                return _pdbPrefabs.TryGetValue("beta_galactosidase", out var g) ? g : null;
            }
            if (lower.Contains("thyroglobulin"))
            {
                matKey = "thyro"; colA = new Color(0.36f, 0.88f, 0.48f); colB = new Color(0.20f, 0.70f, 0.44f);
                return _pdbPrefabs.TryGetValue("thyroglobulin", out var g) ? g : null;
            }
            if (lower.Contains("capsid") || lower.Contains("vlp") || lower.Contains("virus"))
            {
                matKey = "vlp"; colA = new Color(1.00f, 0.34f, 0.28f); colB = new Color(0.98f, 0.62f, 0.30f);
                return _pdbPrefabs.TryGetValue("pp7_vlp", out var g) ? g : null;
            }
            if (lower.Contains("amylase"))
            {
                matKey = "amylase"; colA = new Color(0.68f, 0.54f, 1.00f); colB = new Color(0.50f, 0.36f, 0.92f);
                return _pdbPrefabs.TryGetValue("beta_amylase", out var g) ? g : null;
            }
            matKey = "custom"; colA = new Color(1.0f, 0.62f, 0.16f); colB = new Color(1.0f, 0.88f, 0.36f);
            return _pdbPrefabs.TryGetValue("ribosome_80s", out var fb) ? fb : null;
        }

        private void SpawnAllGroundTruthOverlays()
        {
            if (_manifest == null || _manifest.ground_truth_picks == null) return;
            _gtRoot = new GameObject("CZI_All_Annotated_PDBs").transform;
            _gtRoot.SetParent(transform, false);

            // Spawn ALL annotated complexes (no 60-particle cap!) using shared GPU-instanced materials
            for (int idx = 0; idx < _manifest.ground_truth_picks.Length; idx++)
            {
                var pk = _manifest.ground_truth_picks[idx];
                Vector3 pos = new Vector3(pk.unity_pos[0], pk.unity_pos[1], pk.unity_pos[2]);
                Quaternion rot = (pk.unity_rot != null && pk.unity_rot.Length == 4)
                    ? new Quaternion(pk.unity_rot[0], pk.unity_rot[1], pk.unity_rot[2], pk.unity_rot[3])
                    : UnityEngine.Random.rotation;

                var prefab = ResolvePrefabAndPalette(pk.class_name, out string matKey, out Color colA, out Color colB);
                if (prefab == null) continue;

                var inst = Instantiate(prefab, pos, rot, _gtRoot);
                inst.name = $"PDB_{pk.class_name}_{idx}";
                var tag = inst.AddComponent<MoleculeTintMeta>();
                tag.matKey = matKey;
                tag.colA = colA;
                tag.colB = colB;
            }

            _appliedOverlayMode = -1;
            ApplyOverlayMode();
        }

        private void SpawnDarkMatterBeacons()
        {
            if (_manifest == null || _manifest.dark_matter_candidates == null) return;
            _dmRoot = new GameObject("DarkMatter_Beacons").transform;
            _dmRoot.SetParent(transform, false);

            Material beaconMat = lineUnlitTemplate != null
                ? new Material(lineUnlitTemplate)
                : new Material(Shader.Find("Universal Render Pipeline/Unlit"));
            beaconMat.SetColor("_BaseColor", new Color(1.0f, 0.58f, 0.12f, 0.85f));
            beaconMat.color = new Color(1.0f, 0.58f, 0.12f, 0.85f);

            foreach (var dm in _manifest.dark_matter_candidates)
            {
                var go = new GameObject($"Beacon_{dm.id}");
                go.transform.SetParent(_dmRoot, false);
                go.transform.localPosition = new Vector3(dm.unity_pos[0], dm.unity_pos[1], dm.unity_pos[2]);

                // Crisp 3D equatorial + meridian wireframe reticle sized to the mystery cluster's true physical diameter
                var lr = go.AddComponent<LineRenderer>();
                lr.useWorldSpace = false;
                lr.widthMultiplier = 0.04f;
                lr.sharedMaterial = beaconMat;

                float r = Mathf.Clamp((dm.diameter_nm * 0.5f) * 0.1f, 0.45f, 1.8f);
                const int segs = 20;
                var pts = new List<Vector3>();
                for (int i = 0; i <= segs; i++)
                {
                    float a = (i / (float)segs) * Mathf.PI * 2f;
                    pts.Add(new Vector3(Mathf.Cos(a) * r, Mathf.Sin(a) * r, 0f));
                }
                for (int i = 0; i <= segs; i++)
                {
                    float a = (i / (float)segs) * Mathf.PI * 2f;
                    pts.Add(new Vector3(Mathf.Cos(a) * r, 0f, Mathf.Sin(a) * r));
                }
                lr.positionCount = pts.Count;
                lr.SetPositions(pts.ToArray());
            }

            _dmRoot.gameObject.SetActive(showDarkMatterBeacons);
        }

        private void ApplyOverlayMode()
        {
            if (_gtRoot == null || _appliedOverlayMode == pdbOverlayMode) return;
            _appliedOverlayMode = pdbOverlayMode;

            if (pdbOverlayMode == 0)
            {
                _gtRoot.gameObject.SetActive(false);
                return;
            }

            _gtRoot.gameObject.SetActive(true);
            bool ghost = (pdbOverlayMode == 1);
            Material tmpl = ghost
                ? (moleculeGhostTemplate != null ? moleculeGhostTemplate : moleculeLitTemplate)
                : moleculeLitTemplate;
            if (tmpl == null) return;

            // Share 2 GPU-instanced materials per macromolecule class so 436+ PDBs batch cleanly at 60+ FPS!
            var sharedMats = new Dictionary<string, Material>();
            foreach (var meta in _gtRoot.GetComponentsInChildren<MoleculeTintMeta>(true))
            {
                var renderers = meta.GetComponentsInChildren<Renderer>(true);
                for (int i = 0; i < renderers.Length; i++)
                {
                    string slotKey = $"{meta.matKey}_{(i % 2)}_{ghost}";
                    if (!sharedMats.TryGetValue(slotKey, out Material m))
                    {
                        m = new Material(tmpl);
                        m.enableInstancing = true;
                        Color c = (i % 2 == 0) ? meta.colA : meta.colB;
                        if (ghost) c.a = 0.40f;
                        m.SetColor("_BaseColor", c);
                        m.SetFloat("_Smoothness", ghost ? 0.80f : 0.62f);
                        m.SetColor("_EmissionColor", c * (ghost ? 0.35f : 0.14f));
                        m.EnableKeyword("_EMISSION");
                        sharedMats[slotKey] = m;
                    }
                    renderers[i].sharedMaterial = m;
                }
            }
        }

        private void CreateBoundingBoxVisual()
        {
            var go = new GameObject("TomogramBounds");
            go.transform.SetParent(transform, false);
            _bboxLine = go.AddComponent<LineRenderer>();
            _bboxLine.useWorldSpace = false;
            _bboxLine.widthMultiplier = 0.045f;
            Material mat = lineUnlitTemplate != null
                ? new Material(lineUnlitTemplate)
                : new Material(Shader.Find("Universal Render Pipeline/Unlit"));
            mat.SetColor("_BaseColor", new Color(0.24f, 0.72f, 0.95f, 0.35f));
            mat.color = new Color(0.24f, 0.72f, 0.95f, 0.35f);
            _bboxLine.sharedMaterial = mat;

            Vector3 b = _halfBounds;
            Vector3[] pts = {
                new Vector3(-b.x,-b.y,-b.z), new Vector3( b.x,-b.y,-b.z), new Vector3( b.x, b.y,-b.z), new Vector3(-b.x, b.y,-b.z), new Vector3(-b.x,-b.y,-b.z),
                new Vector3(-b.x,-b.y, b.z), new Vector3( b.x,-b.y, b.z), new Vector3( b.x, b.y, b.z), new Vector3(-b.x, b.y, b.z), new Vector3(-b.x,-b.y, b.z),
                new Vector3( b.x,-b.y, b.z), new Vector3( b.x,-b.y,-b.z), new Vector3( b.x, b.y,-b.z), new Vector3( b.x, b.y, b.z), new Vector3(-b.x, b.y, b.z), new Vector3(-b.x, b.y,-b.z)
            };
            _bboxLine.positionCount = pts.Length;
            _bboxLine.SetPositions(pts);
        }

        void Update()
        {
            HandleInput();
            ApplyOverlayMode();

            if (_bboxLine != null && _bboxLine.gameObject.activeSelf != showBoundingBox)
                _bboxLine.gameObject.SetActive(showBoundingBox);
            if (_dmRoot != null && _dmRoot.gameObject.activeSelf != showDarkMatterBeacons)
                _dmRoot.gameObject.SetActive(showDarkMatterBeacons);

            if (_splatCount <= 0 || _splatMat == null) return;

            SortSplatsIfNeeded();
            RenderSplats();
        }

        private void HandleInput()
        {
            var mouse = Mouse.current;
            var kb = Keyboard.current;

            if (kb != null && !_isTypingNli)
            {
                if (kb.hKey.wasPressedThisFrame) _showHud = !_showHud;
                if (kb.fKey.wasPressedThisFrame) FocusNextGroundTruthParticle();
                if (kb.uKey.wasPressedThisFrame) FocusNextDarkMatterCandidate();
                if (kb.pKey.wasPressedThisFrame) pdbOverlayMode = (pdbOverlayMode + 1) % 3;
                if (kb.gKey.wasPressedThisFrame) renderStyle = (renderStyle + 1) % RenderStyleNames.Length;
                if (kb.rKey.wasPressedThisFrame) useR2Radiative = !useR2Radiative;
                if (kb.bKey.wasPressedThisFrame) ToggleWbpVsRawTiltAB();
                if (kb.digit1Key.wasPressedThisFrame) colorMode = 0;
                if (kb.digit2Key.wasPressedThisFrame) colorMode = 1;
                if (kb.digit3Key.wasPressedThisFrame) colorMode = 2;
                if (kb.digit4Key.wasPressedThisFrame) colorMode = 3;
                if (kb.digit5Key.wasPressedThisFrame) colorMode = 4;
                if (kb.digit6Key.wasPressedThisFrame) colorMode = 5;

                if (kb.equalsKey.isPressed || kb.numpadPlusKey.isPressed)
                {
                    _orbitDist = Mathf.Clamp(_orbitDist * (1f - 1.5f * Time.deltaTime), 2.5f, 120f);
                    UpdateCameraTransform();
                }
                if (kb.minusKey.isPressed || kb.numpadMinusKey.isPressed)
                {
                    _orbitDist = Mathf.Clamp(_orbitDist * (1f + 1.5f * Time.deltaTime), 2.5f, 120f);
                    UpdateCameraTransform();
                }

                float flySpeed = 10.0f * Time.deltaTime * (kb.leftShiftKey.isPressed ? 2.2f : 1.0f);
                Vector3 move = Vector3.zero;
                if (kb.wKey.isPressed) move += _cam.transform.forward;
                if (kb.sKey.isPressed) move -= _cam.transform.forward;
                if (kb.dKey.isPressed) move += _cam.transform.right;
                if (kb.aKey.isPressed) move -= _cam.transform.right;
                if (kb.eKey.isPressed) move += _cam.transform.up;
                if (kb.qKey.isPressed) move -= _cam.transform.up;
                if (move.sqrMagnitude > 0f)
                {
                    _orbitTarget += move.normalized * flySpeed;
                    UpdateCameraTransform();
                }
            }

            if (mouse == null) return;

            Vector2 mPos = mouse.position.ReadValue();
            float uiScale = GetUiScale();
            float uiW = Screen.width / uiScale;
            float mLogicalX = mPos.x / uiScale;
            bool overHud = _showHud && (mLogicalX < 312f || (_hasSelection && mLogicalX > uiW - 310f));
            if (overHud) return;
            if (_isTypingNli && (mouse.leftButton.wasPressedThisFrame || mouse.rightButton.wasPressedThisFrame))
            {
                _isTypingNli = false;
                GUI.FocusControl(null);
            }

            bool shiftHeld = kb != null && (kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed);
            if (shiftHeld && mouse.leftButton.wasPressedThisFrame)
            {
                PickSplatUnderCursor(mPos);
                return;
            }

            Vector2 delta = mouse.delta.ReadValue();
            if (mouse.leftButton.isPressed)
            {
                _orbitYaw += delta.x * 0.28f;
                _orbitPitch = Mathf.Clamp(_orbitPitch - delta.y * 0.28f, -85f, 85f);
                UpdateCameraTransform();
            }
            else if (mouse.rightButton.isPressed || mouse.middleButton.isPressed)
            {
                float panScale = _orbitDist * 0.0016f;
                _orbitTarget -= _cam.transform.right * (delta.x * panScale);
                _orbitTarget -= _cam.transform.up * (delta.y * panScale);
                UpdateCameraTransform();
            }

            float scroll = mouse.scroll.ReadValue().y;
            if (Mathf.Abs(scroll) > 0.005f)
            {
                float factor = Mathf.Clamp(scroll * 0.0045f, -0.22f, 0.22f);
                _orbitDist = Mathf.Clamp(_orbitDist * (1f - factor), 2.5f, 120f);
                UpdateCameraTransform();
            }
        }

        private void UpdateCameraTransform()
        {
            if (_cam == null) return;
            Quaternion rot = Quaternion.Euler(_orbitPitch, _orbitYaw, 0f);
            _cam.transform.position = _orbitTarget + rot * new Vector3(0f, 0f, -_orbitDist);
            _cam.transform.LookAt(_orbitTarget);
        }

        private void ToggleWbpVsRawTiltAB()
        {
            int idxWbp = _availablePrefixes.IndexOf("cell_10301");
            int idxRaw = _availablePrefixes.IndexOf("rawtilt_10301");
            if (idxWbp < 0 || idxRaw < 0) return;
            LoadDataset(_activeDatasetIdx == idxWbp ? idxRaw : idxWbp);
        }

        private void FocusDarkMatterById(string dmId)
        {
            if (_manifest == null || _manifest.dark_matter_candidates == null || string.IsNullOrEmpty(dmId)) return;
            for (int i = 0; i < _manifest.dark_matter_candidates.Length; i++)
            {
                var dm = _manifest.dark_matter_candidates[i];
                if (string.Equals(dm.id, dmId.Trim(), StringComparison.OrdinalIgnoreCase))
                {
                    _darkMatterIndex = i;
                    Vector3 p = new Vector3(dm.unity_pos[0], dm.unity_pos[1], dm.unity_pos[2]);
                    _orbitTarget = p;
                    _orbitDist = 9.0f;
                    showDarkMatterBeacons = true;
                    UpdateCameraTransform();
                    SelectPosition(p, dm);
                    return;
                }
            }
        }

        private void FocusGroundTruthByClass(string classQuery)
        {
            if (_manifest == null || _manifest.ground_truth_picks == null || string.IsNullOrEmpty(classQuery)) return;
            string q = classQuery.Trim().ToLowerInvariant();
            for (int i = 0; i < _manifest.ground_truth_picks.Length; i++)
            {
                var pk = _manifest.ground_truth_picks[i];
                if ((pk.class_name ?? "").ToLowerInvariant().Contains(q))
                {
                    _tourIndex = i;
                    Vector3 p = new Vector3(pk.unity_pos[0], pk.unity_pos[1], pk.unity_pos[2]);
                    _orbitTarget = p;
                    _orbitDist = 8.0f;
                    UpdateCameraTransform();
                    SelectPosition(p, null);
                    return;
                }
            }
        }

        private void FocusNextDarkMatterCandidate()
        {
            if (_manifest == null || _manifest.dark_matter_candidates == null || _manifest.dark_matter_candidates.Length == 0) return;
            _darkMatterIndex = (_darkMatterIndex + 1) % _manifest.dark_matter_candidates.Length;
            var dm = _manifest.dark_matter_candidates[_darkMatterIndex];
            Vector3 p = new Vector3(dm.unity_pos[0], dm.unity_pos[1], dm.unity_pos[2]);
            _orbitTarget = p;
            _orbitDist = 9.0f;
            colorMode = 5; // Switch into Dark Matter spotlight mode automatically!
            showDarkMatterBeacons = true;
            UpdateCameraTransform();
            SelectPosition(p, dm);
        }

        private void FocusNextGroundTruthParticle()
        {
            if (_manifest == null || _manifest.ground_truth_picks == null || _manifest.ground_truth_picks.Length == 0) return;
            _tourIndex = (_tourIndex + 1) % _manifest.ground_truth_picks.Length;
            var pk = _manifest.ground_truth_picks[_tourIndex];
            Vector3 p = new Vector3(pk.unity_pos[0], pk.unity_pos[1], pk.unity_pos[2]);
            _orbitTarget = p;
            _orbitDist = 8.0f;
            UpdateCameraTransform();
            SelectPosition(p, null);
        }

        private void PickSplatUnderCursor(Vector2 screenPos)
        {
            if (_splatsCpu == null || _cam == null) return;
            Ray ray = _cam.ScreenPointToRay(screenPos);
            GetClipBounds(out Vector3 cMin, out Vector3 cMax);

            int bestIdx = -1;
            float bestScore = -1e9f;

            for (int i = 0; i < _splatCount; i++)
            {
                var s = _splatsCpu[i];
                if (s.scalarDensity < densityMin || s.scalarDensity > densityMax) continue;
                if (s.pos.x < cMin.x || s.pos.y < cMin.y || s.pos.z < cMin.z ||
                    s.pos.x > cMax.x || s.pos.y > cMax.y || s.pos.z > cMax.z) continue;

                Vector3 wp = transform.TransformPoint(s.pos);
                Vector3 toP = wp - ray.origin;
                float proj = Vector3.Dot(toP, ray.direction);
                if (proj < 0.2f) continue;

                float perpDist = (toP - ray.direction * proj).magnitude;
                if (perpDist > 0.75f) continue;

                float score = s.scalarDensity * 3.0f - perpDist * 2.5f - proj * 0.03f;
                if (score > bestScore)
                {
                    bestScore = score;
                    bestIdx = i;
                }
            }

            if (bestIdx >= 0) SelectPosition(_splatsCpu[bestIdx].pos, null);
        }

        private void SelectPosition(Vector3 localPos, DarkMatterCandidate knownDm)
        {
            _selectionVersion++;
            _medGemmaResponse = "";
            _hasSelection = true;
            _selectedUnityPos = localPos;
            _selectedOrigAngstrom = UnityPosToOrigAngstrom(localPos);
            _selDarkMatter = knownDm;

            // Match to nearest discovered dark-matter candidate if user Shift+Clicked near one
            if (_selDarkMatter == null && _manifest != null && _manifest.dark_matter_candidates != null)
            {
                float bestDm = 1.8f;
                foreach (var dm in _manifest.dark_matter_candidates)
                {
                    Vector3 dp = new Vector3(dm.unity_pos[0], dm.unity_pos[1], dm.unity_pos[2]);
                    float d = Vector3.Distance(dp, localPos);
                    if (d < bestDm)
                    {
                        bestDm = d;
                        _selDarkMatter = dm;
                    }
                }
            }

            float sumD = 0, sumP = 0, sumL = 0, sumS = 0, sumW = 0;
            Vector3 bMin = localPos, bMax = localPos;
            const float rad = 1.4f;
            float rad2 = rad * rad;

            for (int i = 0; i < _splatCount; i++)
            {
                var s = _splatsCpu[i];
                if (s.scalarDensity < densityMin) continue;
                float d2 = (s.pos - localPos).sqrMagnitude;
                if (d2 <= rad2)
                {
                    float w = s.scalarDensity;
                    sumD += s.scalarDensity * w;
                    sumP += s.planarity * w;
                    sumL += s.linearity * w;
                    sumS += s.sphericity * w;
                    sumW += w;
                    if (s.scalarDensity > Mathf.Max(densityMin, 0.35f))
                    {
                        bMin = Vector3.Min(bMin, s.pos);
                        bMax = Vector3.Max(bMax, s.pos);
                    }
                }
            }

            if (sumW > 1e-5f)
            {
                _selDensity = sumD / sumW;
                _selPlanarity = sumP / sumW;
                _selLinearity = sumL / sumW;
                _selSphericity = sumS / sumW;
                _selEstDiamNm = _selDarkMatter != null
                    ? _selDarkMatter.diameter_nm
                    : Mathf.Clamp((bMax - bMin).magnitude * 10f * 0.85f, 8f, 36f);
            }
            else
            {
                _selDensity = _selPlanarity = _selLinearity = _selSphericity = 0f;
                _selEstDiamNm = _selDarkMatter != null ? _selDarkMatter.diameter_nm : 16f;
            }

            _selNearestGt = "";
            float bestGt = 1.8f;
            if (_manifest != null && _manifest.ground_truth_picks != null)
            {
                foreach (var pk in _manifest.ground_truth_picks)
                {
                    Vector3 gp = new Vector3(pk.unity_pos[0], pk.unity_pos[1], pk.unity_pos[2]);
                    float d = Vector3.Distance(gp, localPos);
                    if (d < bestGt)
                    {
                        bestGt = d;
                        _selNearestGt = $"{pk.class_name} ({d * 10f:F1} nm away)";
                    }
                }
            }

            if (_selDarkMatter != null)
            {
                _medGemmaResponse =
                    $"[{_selDarkMatter.id} · Unannotated Dark Matter]\n" +
                    $"• Size: ~{_selDarkMatter.diameter_nm:F1} nm ({_selDarkMatter.volume_nm3:F0} nm³) · Peak D={_selDarkMatter.peak_density:F2}\n" +
                    $"• Context: {_selDarkMatter.compartment_clue}\n" +
                    $"• Hypotheses: {_selDarkMatter.hypotheses}";
            }

            UpdateOrthogonalSliceTextures(localPos);
        }

        private Vector3 UnityPosToSubvolVoxel(Vector3 localPos)
        {
            float unityPerVox = _manifest.nm_per_voxel * _manifest.unity_units_per_nm;
            return new Vector3(
                localPos.x / unityPerVox + _volX * 0.5f,
                localPos.y / unityPerVox + _volY * 0.5f,
                localPos.z / unityPerVox + _volZ * 0.5f
            );
        }

        private Vector3 UnityPosToOrigAngstrom(Vector3 localPos)
        {
            Vector3 sv = UnityPosToSubvolVoxel(localPos);
            float ox = sv.x + _manifest.crop_origin_zyx[2];
            float oy = sv.y + _manifest.crop_origin_zyx[1];
            float oz = sv.z + _manifest.crop_origin_zyx[0];
            return new Vector3(ox, oy, oz) * _manifest.voxel_spacing_angstrom;
        }

        private void UpdateOrthogonalSliceTextures(Vector3 localPos)
        {
            if (_rawVolumeU8 == null || _rawVolumeU8.Length == 0) return;
            Vector3 sv = UnityPosToSubvolVoxel(localPos);
            int cx = Mathf.Clamp(Mathf.RoundToInt(sv.x), 0, _volX - 1);
            int cy = Mathf.Clamp(Mathf.RoundToInt(sv.y), 0, _volY - 1);
            int cz = Mathf.Clamp(Mathf.RoundToInt(sv.z), 0, _volZ - 1);

            int half = SliceCropSize / 2;
            Color32[] xy = new Color32[SliceCropSize * SliceCropSize];
            Color32[] xz = new Color32[SliceCropSize * SliceCropSize];
            Color32[] yz = new Color32[SliceCropSize * SliceCropSize];

            for (int v = 0; v < SliceCropSize; v++)
            {
                for (int u = 0; u < SliceCropSize; u++)
                {
                    int du = u - half;
                    int dv = v - half;
                    int idx = v * SliceCropSize + u;
                    bool cross = (Mathf.Abs(du) == 0 && Mathf.Abs(dv) <= 7) || (Mathf.Abs(dv) == 0 && Mathf.Abs(du) <= 7);

                    xy[idx] = cross ? new Color32(255, 190, 50, 255) : SampleVolColor(cx + du, cy + dv, cz);
                    xz[idx] = cross ? new Color32(80, 230, 255, 255) : SampleVolColor(cx + du, cy, cz + dv);
                    yz[idx] = cross ? new Color32(255, 110, 175, 255) : SampleVolColor(cx, cy + du, cz + dv);
                }
            }

            _sliceXY.SetPixels32(xy); _sliceXY.Apply(false);
            _sliceXZ.SetPixels32(xz); _sliceXZ.Apply(false);
            _sliceYZ.SetPixels32(yz); _sliceYZ.Apply(false);
        }

        private Color32 SampleVolColor(int x, int y, int z)
        {
            if (x < 0 || x >= _volX || y < 0 || y >= _volY || z < 0 || z >= _volZ)
                return new Color32(8, 12, 22, 255);
            byte val = _rawVolumeU8[(z * _volY + y) * _volX + x];
            byte r = (byte)Mathf.Min(255, val * 0.92f + 8);
            byte g = (byte)Mathf.Min(255, val * 1.02f + 12);
            byte b = (byte)Mathf.Min(255, val * 1.12f + 18);
            return new Color32(r, g, b, 255);
        }

        private void DropCitizenPick(string className)
        {
            if (!_hasSelection) return;
            var prefab = ResolvePrefabAndPalette(className, out _, out Color colA, out Color colB);
            GameObject go = prefab != null
                ? Instantiate(prefab, _citizenRoot, false)
                : new GameObject($"Pick_{className}");
            if (prefab == null) go.transform.SetParent(_citizenRoot, false);
            go.transform.localPosition = _selectedUnityPos;
            go.transform.localRotation = Quaternion.identity;

            if (moleculeLitTemplate != null && prefab != null)
            {
                var renderers = go.GetComponentsInChildren<Renderer>(true);
                for (int i = 0; i < renderers.Length; i++)
                {
                    var m = new Material(moleculeLitTemplate);
                    Color c = (i % 2 == 0) ? Color.Lerp(colA, new Color(1f, 0.88f, 0.30f), 0.4f) : colB;
                    m.SetColor("_BaseColor", c);
                    m.SetFloat("_Smoothness", 0.68f);
                    m.SetColor("_EmissionColor", c * 0.30f);
                    m.EnableKeyword("_EMISSION");
                    renderers[i].sharedMaterial = m;
                }
            }

            go.name = $"CitizenPick_{_citizenPicks.Count + 1}_{className}";
            _citizenPicks.Add(new CitizenPick
            {
                className = className,
                unityPos = _selectedUnityPos,
                origAngstrom = _selectedOrigAngstrom,
                density = _selDensity,
                planarity = _selPlanarity,
                linearity = _selLinearity,
                sphericity = _selSphericity,
                markerObj = go
            });
            _exportStatus = $"Tagged discovery #{_citizenPicks.Count}: {className}";
        }

        private void ExportCopickLocalAndBridge()
        {
            if (_citizenPicks.Count == 0)
            {
                _exportStatus = "Tag at least 1 structure first (press [U] or Shift+Click -> Tag).";
                return;
            }

            try { WriteLocalAnnotations(); }
            catch (Exception e) when (e is IOException || e is UnauthorizedAccessException ||
                                      e is ArgumentException || e is InvalidDataException || e is NotSupportedException)
            {
                _exportStatus = $"Export incomplete. Tags retained. {e.Message}";
                Debug.LogError(_exportStatus);
            }
        }

        private void WriteLocalAnnotations()
        {
            string run = _manifest.run_name;
            if (string.IsNullOrWhiteSpace(run) || run == "." || run == ".." ||
                run.IndexOfAny(new[] { '/', (char)92, ':' }) >= 0 || Array.Exists(run.ToCharArray(), char.IsControl))
                throw new InvalidDataException("Invalid run name");
            string candidateCryoRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
            if (!Directory.Exists(Path.Combine(candidateCryoRoot, "exports")))
                candidateCryoRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", ".."));
            string outRoot = Directory.Exists(Path.Combine(candidateCryoRoot, "exports"))
                ? Path.Combine(candidateCryoRoot, "exports", "copick_picks", _manifest.run_name, "Picks")
                : Path.Combine(Application.persistentDataPath, "copick_picks", _manifest.run_name, "Picks");
            Directory.CreateDirectory(outRoot);

            string sessionId = DateTime.UtcNow.ToString("yyyyMMddTHHmmssZ", CultureInfo.InvariantCulture)
                + "-" + Guid.NewGuid().ToString("N");
            var grouped = new Dictionary<string, List<CitizenPick>>();
            foreach (var pk in _citizenPicks)
            {
                if (!grouped.ContainsKey(pk.className)) grouped[pk.className] = new List<CitizenPick>();
                grouped[pk.className].Add(pk);
            }

            int filesWritten = 0;
            foreach (var kv in grouped)
            {
                var sb = new StringBuilder();
                sb.AppendLine("{");
                sb.AppendLine($"  \"pickable_object_name\": \"{kv.Key}\",");
                sb.AppendLine("  \"user_id\": \"cryosplat-citizen-scientist\",");
                sb.AppendLine($"  \"session_id\": \"{sessionId}\",");
                sb.AppendLine($"  \"run_name\": \"{EscapeJson(run)}\",");
                sb.AppendLine(FormattableString.Invariant($"  \"voxel_spacing\": {_manifest.voxel_spacing_angstrom:F3},"));
                sb.AppendLine("  \"unit\": \"angstrom\",");
                // A cursor tag records a position only. The identity matrix is a placeholder.
                sb.AppendLine("  \"trust_orientation\": false,");
                sb.AppendLine("  \"points\": [");
                for (int i = 0; i < kv.Value.Count; i++)
                {
                    var p = kv.Value[i];
                    string comma = (i + 1 < kv.Value.Count) ? "," : "";
                    sb.AppendLine("    {");
                    sb.AppendLine(FormattableString.Invariant($"      \"location\": {{ \"x\": {p.origAngstrom.x:F2}, \"y\": {p.origAngstrom.y:F2}, \"z\": {p.origAngstrom.z:F2} }},"));
                    sb.AppendLine("      \"transformation_\": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],");
                    sb.AppendLine($"      \"instance_id\": {i + 1},");
                    sb.AppendLine("      \"score\": 1.0");
                    sb.AppendLine($"    }}{comma}");
                }
                sb.AppendLine("  ]");
                sb.AppendLine("}");
                string path = Path.Combine(outRoot, $"cryosplat_{sessionId}_{kv.Key}.json");
                using (var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                using (var writer = new StreamWriter(file, new UTF8Encoding(false)))
                    writer.Write(sb.ToString());
                filesWritten++;
            }

            _exportStatus = $"Exported {_citizenPicks.Count} picks ({filesWritten} Copick JSONs)";
        }

        private IEnumerator ProbeBridgeHealth()
        {
            Task<string> task = LocalHttp.GetStringAsync($"{bridgeBaseUrl}/health");
            while (!task.IsCompleted) yield return null;

            if (!task.IsFaulted && !task.IsCanceled)
            {
                var h = JsonUtility.FromJson<BridgeHealthResp>(task.Result);
                if (h != null && h.backend == "mlx" && !string.IsNullOrEmpty(h.mlx_model))
                {
                    string shortName = h.mlx_model.Contains("/") ? h.mlx_model.Substring(h.mlx_model.LastIndexOf('/') + 1) : h.mlx_model;
                    _bridgeStatus = $"✓ Local MLX Ready: {shortName}";
                }
                else
                {
                    _bridgeStatus = "✓ Connected: Local MedGemma 2 bridge (127.0.0.1:8765)";
                }
                Debug.Log($"[CryoSplat] {_bridgeStatus}");
            }
            else
            {
                _bridgeStatus = "Offline mode (run Launch_CryoSplat.command for MLX MedGemma 2)";
                Debug.LogWarning($"[CryoSplat] Bridge unreachable at {bridgeBaseUrl}/health");
            }
        }

        private IEnumerator QueryMedGemmaSelectedPick()
        {
            if (!_hasSelection || _isQueryingBridge) yield break;
            int requestedSelection = _selectionVersion;
            _isQueryingBridge = true;
            _medGemmaResponse = "Sending tri-plane (XY + XZ + YZ) Cryo-ET slices + tissue & consensus context to local Apple MLX MedGemma 2...";

            string xyB64 = _sliceXY != null ? Convert.ToBase64String(_sliceXY.EncodeToPNG()) : "";
            string xzB64 = _sliceXZ != null ? Convert.ToBase64String(_sliceXZ.EncodeToPNG()) : "";
            string yzB64 = _sliceYZ != null ? Convert.ToBase64String(_sliceYZ.EncodeToPNG()) : "";
            string specTitle = _manifest?.specimen_context?.short_title ?? "";
            string specTissue = _manifest?.specimen_context?.tissue_type ?? "";
            string dsLabel = (_activeDatasetIdx >= 0 && _activeDatasetIdx < _availableLabels.Count) ? _availableLabels[_activeDatasetIdx] : "CryoSplat 3DGS";
            string compClue = _selDarkMatter != null ? _selDarkMatter.compartment_clue : "Selected directly in 3D";

            string json = "{" +
                $"\"specimen_title\":\"{EscapeJson(specTitle)}\"," +
                $"\"specimen_tissue\":\"{EscapeJson(specTissue)}\"," +
                $"\"dataset_label\":\"{EscapeJson(dsLabel)} (XY, XZ missing-wedge, YZ orthogonal planes)\"," +
                $"\"compartment_clue\":\"{EscapeJson(compClue)}\"," +
                $"\"orig_angstrom\":[{_selectedOrigAngstrom.x.ToString("F1", CultureInfo.InvariantCulture)},{_selectedOrigAngstrom.y.ToString("F1", CultureInfo.InvariantCulture)},{_selectedOrigAngstrom.z.ToString("F1", CultureInfo.InvariantCulture)}]," +
                $"\"density\":{_selDensity.ToString("F3", CultureInfo.InvariantCulture)}," +
                $"\"planarity\":{_selPlanarity.ToString("F3", CultureInfo.InvariantCulture)}," +
                $"\"linearity\":{_selLinearity.ToString("F3", CultureInfo.InvariantCulture)}," +
                $"\"sphericity\":{_selSphericity.ToString("F3", CultureInfo.InvariantCulture)}," +
                $"\"estimated_diameter_nm\":{_selEstDiamNm.ToString("F1", CultureInfo.InvariantCulture)}," +
                $"\"nearest_gt_class\":\"{EscapeJson(_selNearestGt)}\"," +
                $"\"slices_png_base64\":[\"{xyB64}\",\"{xzB64}\",\"{yzB64}\"]" +
                "}";

            Task<HttpResponseMessage> postTask = LocalHttp.PostAsync(
                $"{bridgeBaseUrl}/analyze_pick",
                new StringContent(json, Encoding.UTF8, "application/json")
            );
            while (!postTask.IsCompleted) yield return null;

            string respBody = null;
            bool ok = false;
            if (!postTask.IsFaulted && !postTask.IsCanceled && postTask.Result.IsSuccessStatusCode)
            {
                Task<string> readTask = postTask.Result.Content.ReadAsStringAsync();
                while (!readTask.IsCompleted) yield return null;
                if (!readTask.IsFaulted && !readTask.IsCanceled)
                {
                    respBody = readTask.Result;
                    ok = true;
                }
            }
            _isQueryingBridge = false;
            if (!_hasSelection || requestedSelection != _selectionVersion) yield break;

            if (ok && !string.IsNullOrEmpty(respBody))
            {
                var parsed = JsonUtility.FromJson<BridgeAnalysisResp>(respBody);
                string perfTag = parsed.generation_tps > 0.1f ? $" · {parsed.generation_tps:F1} tok/s · {parsed.elapsed_s:F1}s" : "";
                _medGemmaResponse = $"[{parsed.source}{perfTag}]\n{parsed.analysis}";
                _bridgeStatus = $"✓ Local MLX Active ({parsed.generation_tps:F1} tok/s)";
            }
            else if (_selDarkMatter != null)
            {
                _medGemmaResponse =
                    $"[Offline Dark Matter Dossier: {_selDarkMatter.id}]\n" +
                    $"• {_selDarkMatter.compartment_clue}\n" +
                    $"• Est. size ~{_selDarkMatter.diameter_nm:F1} nm ({_selDarkMatter.volume_nm3:F0} nm³)\n" +
                    $"• Top candidates: {_selDarkMatter.hypotheses}";
            }
            else
            {
                string morph = _selPlanarity > 0.48f ? "Planar lipid bilayer / membrane"
                             : _selLinearity > 0.45f ? "Filamentous / tubular structure"
                             : "Globular macromolecular cluster";
                _medGemmaResponse =
                    $"[Offline Biophysics @ ({_selectedOrigAngstrom.x:F0}, {_selectedOrigAngstrom.y:F0}, {_selectedOrigAngstrom.z:F0}) Å]\n" +
                    $"• {morph} (~{_selEstDiamNm:F0} nm)\n" +
                    $"• Sheet={_selPlanarity:F2} Tube={_selLinearity:F2} Glob={_selSphericity:F2} · D={_selDensity:F2}\n" +
                    (string.IsNullOrEmpty(_selNearestGt) ? "• Status: Unannotated Dark Matter region!" : $"• Nearest CZI ref: {_selNearestGt}");
            }
        }

        private IEnumerator SteerSceneWithMedGemma(string commandText)
        {
            if (_isSteeringNli || string.IsNullOrWhiteSpace(commandText)) yield break;
            _isSteeringNli = true;
            _nliStatus = "MedGemma 2 (MLX) planning scene changes...";

            string curPrefix = (_activeDatasetIdx >= 0 && _activeDatasetIdx < _availablePrefixes.Count) ? _availablePrefixes[_activeDatasetIdx] : "cell_10301";
            var dmSb = new StringBuilder("[");
            if (_manifest != null && _manifest.dark_matter_candidates != null)
            {
                int lim = Mathf.Min(10, _manifest.dark_matter_candidates.Length);
                for (int i = 0; i < lim; i++)
                {
                    var d = _manifest.dark_matter_candidates[i];
                    if (i > 0) dmSb.Append(",");
                    dmSb.Append($"{{\"id\":\"{EscapeJson(d.id)}\",\"diam_nm\":{d.diameter_nm.ToString("F1", CultureInfo.InvariantCulture)},\"mem_nm\":{d.membrane_dist_nm.ToString("F1", CultureInfo.InvariantCulture)},\"clue\":\"{EscapeJson(d.compartment_clue)}\"}}");
                }
            }
            dmSb.Append("]");

            string payload = "{" +
                $"\"command\":\"{EscapeJson(commandText)}\"," +
                $"\"current_state\":{{\"dataset\":\"{EscapeJson(curPrefix)}\",\"color_mode\":{colorMode},\"pdb_overlay_mode\":{pdbOverlayMode},\"density_min\":{densityMin.ToString("F2", CultureInfo.InvariantCulture)},\"use_r2_radiative\":{(useR2Radiative ? "true" : "false")},\"enable_z_slab\":{(enableZSlab ? "true" : "false")}}}," +
                $"\"dark_matter_summary\":{dmSb}" +
                "}";

            Task<HttpResponseMessage> postTask = LocalHttp.PostAsync(
                $"{bridgeBaseUrl}/steer_scene",
                new StringContent(payload, Encoding.UTF8, "application/json")
            );
            while (!postTask.IsCompleted) yield return null;

            string respBody = null;
            bool ok = false;
            if (!postTask.IsFaulted && !postTask.IsCanceled && postTask.Result.IsSuccessStatusCode)
            {
                Task<string> readTask = postTask.Result.Content.ReadAsStringAsync();
                while (!readTask.IsCompleted) yield return null;
                if (!readTask.IsFaulted && !readTask.IsCanceled)
                {
                    respBody = readTask.Result;
                    ok = true;
                }
            }
            _isSteeringNli = false;

            if (!ok || string.IsNullOrEmpty(respBody))
            {
                _nliStatus = "Bridge offline — start Launch_CryoSplat.command or pipeline/medgemma_bridge.py";
                yield break;
            }

            var resp = JsonUtility.FromJson<BridgeSteerResp>(respBody);
            if (resp != null && resp.actions != null)
            {
                // Apply dataset switch FIRST so subsequent focus/color commands apply to the newly loaded dataset!
                foreach (var act in resp.actions)
                {
                    if (act.key == "dataset")
                    {
                        int idx = _availablePrefixes.IndexOf(act.val);
                        if (idx >= 0 && idx != _activeDatasetIdx) LoadDataset(idx);
                    }
                }
                foreach (var act in resp.actions)
                {
                    switch (act.key)
                    {
                        case "color_mode":
                            if (int.TryParse(act.val, out int cm)) colorMode = Mathf.Clamp(cm, 0, ColorModeNames.Length - 1);
                            break;
                        case "pdb_overlay_mode":
                            if (int.TryParse(act.val, out int pm)) pdbOverlayMode = Mathf.Clamp(pm, 0, 2);
                            break;
                        case "density_min":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float dm)) densityMin = Mathf.Clamp(dm, 0.05f, 0.85f);
                            break;
                        case "opacity_gain":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float og)) opacityGain = Mathf.Clamp(og, 0.1f, 3.0f);
                            break;
                        case "scale_multiplier":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float sm)) scaleMultiplier = Mathf.Clamp(sm, 0.25f, 2.2f);
                            break;
                        case "shading_strength":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float sh)) shadingStrength = Mathf.Clamp(sh, 0.0f, 1.0f);
                            break;
                        case "render_style":
                            if (int.TryParse(act.val, out int rs)) renderStyle = Mathf.Clamp(rs, 0, RenderStyleNames.Length - 1);
                            break;
                        case "ao_strength":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float ao)) aoStrength = Mathf.Clamp(ao, 0.0f, 1.5f);
                            break;
                        case "depth_cue":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float dc)) depthCue = Mathf.Clamp(dc, 0.0f, 1.0f);
                            break;
                        case "use_r2_radiative":
                            if (bool.TryParse(act.val, out bool r2)) useR2Radiative = r2;
                            break;
                        case "enable_z_slab":
                            if (bool.TryParse(act.val, out bool zs)) enableZSlab = zs;
                            break;
                        case "slab_center_z":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float scz)) slabCenterZ = Mathf.Clamp01(scz);
                            break;
                        case "slab_thickness_z":
                            if (float.TryParse(act.val, NumberStyles.Float, CultureInfo.InvariantCulture, out float stz)) slabThicknessZ = Mathf.Clamp(stz, 0.06f, 0.9f);
                            break;
                        case "show_dark_matter_beacons":
                            if (bool.TryParse(act.val, out bool sb)) showDarkMatterBeacons = sb;
                            break;
                        case "focus_dark_matter_id":
                            FocusDarkMatterById(act.val);
                            break;
                        case "focus_gt_class":
                            FocusGroundTruthByClass(act.val);
                            break;
                    }
                }
                _forceSort = true;
                string perf = resp.generation_tps > 0.1f ? $" ({resp.generation_tps:F1} tok/s · {resp.elapsed_s:F1}s)" : "";
                _nliStatus = $"[MedGemma 2{perf}] {resp.explanation}";
            }
            else
            {
                _nliStatus = "No scene changes returned.";
            }
        }

        [Serializable]
        private class BridgeHealthResp { public string status; public string backend; public string mlx_model; public bool mlx_loaded; }
        [Serializable]
        private class BridgeAnalysisResp { public string source; public string analysis; public float elapsed_s; public float generation_tps; }
        [Serializable]
        private class SteerActionItem { public string key; public string val; }
        [Serializable]
        private class BridgeSteerResp { public string source; public string explanation; public SteerActionItem[] actions; public float elapsed_s; public float generation_tps; }
        private static string EscapeJson(string s) => (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", " ");

        private void GetClipBounds(out Vector3 cMin, out Vector3 cMax)
        {
            cMin = -_halfBounds - Vector3.one * 0.5f;
            cMax = _halfBounds + Vector3.one * 0.5f;
            if (enableZSlab)
            {
                float zCenter = Mathf.Lerp(-_halfBounds.z, _halfBounds.z, slabCenterZ);
                float zHalf = _halfBounds.z * slabThicknessZ;
                cMin.z = zCenter - zHalf;
                cMax.z = zCenter + zHalf;
            }
        }

        private void SortSplatsIfNeeded()
        {
            if (sortCompute == null || _cam == null) return;
            _framesSinceSort++;
            Vector3 cp = _cam.transform.position;
            Vector3 cf = _cam.transform.forward;

            bool camMoved = Vector3.SqrMagnitude(cp - _lastSortCamPos) >= 0.004f || Vector3.Dot(cf, _lastSortCamFwd) <= 0.9992f;
            if (!_forceSort && (!camMoved || _framesSinceSort < 2)) return;

            _forceSort = false;
            _framesSinceSort = 0;
            _lastSortCamPos = cp;
            _lastSortCamFwd = cf;

            int groups = Mathf.CeilToInt(_sortCount / 256f);
            sortCompute.SetBuffer(_kernelDepths, "_Splats", _splatBuffer);
            sortCompute.SetBuffer(_kernelDepths, "_SortBuffer", _sortBuffer);
            sortCompute.SetInt("_SplatCount", _splatCount);
            sortCompute.SetInt("_SortCount", _sortCount);
            sortCompute.SetVector("_CamPos", cp);
            sortCompute.SetVector("_CamForward", cf);
            sortCompute.SetMatrix("_LocalToWorld", transform.localToWorldMatrix);
            sortCompute.Dispatch(_kernelDepths, groups, 1, 1);

            sortCompute.SetBuffer(_kernelBitonic, "_SortBuffer", _sortBuffer);
            for (int k = 2; k <= _sortCount; k <<= 1)
            {
                for (int j = k >> 1; j > 0; j >>= 1)
                {
                    sortCompute.SetInt("_BitonicK", k);
                    sortCompute.SetInt("_BitonicJ", j);
                    sortCompute.Dispatch(_kernelBitonic, groups, 1, 1);
                }
            }
        }

        private void RenderSplats()
        {
            GetClipBounds(out Vector3 cMin, out Vector3 cMax);
            _splatMat.SetMatrix("_SplatLocalToWorld", transform.localToWorldMatrix);
            _splatMat.SetFloat("_OpacityGain", opacityGain);
            _splatMat.SetFloat("_ScaleMultiplier", scaleMultiplier);
            _splatMat.SetFloat("_DensityMin", densityMin);
            _splatMat.SetFloat("_DensityMax", densityMax);
            _splatMat.SetFloat("_Gamma", densityGamma);
            _splatMat.SetFloat("_ShadingStrength", shadingStrength);
            _splatMat.SetFloat("_UseR2Radiative", useR2Radiative ? 1.0f : 0.0f);
            _splatMat.SetInt("_ColorMode", colorMode);
            _splatMat.SetInt("_RenderStyle", renderStyle);
            _splatMat.SetFloat("_AoStrength", aoStrength);
            _splatMat.SetFloat("_DepthCue", depthCue);
            _splatMat.SetFloat("_CoherenceMin", coherenceMin);
            _splatMat.SetFloat("_FocusDepth", _orbitDist);
            _splatMat.SetFloat("_VolumeRadius", _halfBounds.magnitude);
            _splatMat.SetColor("_BgColor", _cam != null ? _cam.backgroundColor : new Color(0.018f, 0.028f, 0.052f, 1f));
            _splatMat.SetVector("_ClipMin", cMin);
            _splatMat.SetVector("_ClipMax", cMax);
            _splatMat.SetVector("_HighlightPos", _selectedUnityPos);
            _splatMat.SetFloat("_HighlightRadius", _hasSelection ? 1.8f : 0f);

            var rp = new RenderParams(_splatMat) { worldBounds = new Bounds(transform.position, _halfBounds * 4f + Vector3.one * 25f) };
            Graphics.RenderPrimitives(rp, MeshTopology.Triangles, _splatCount * 6);
        }

        private void EnsureGuiStyles()
        {
            if (_panelStyle != null) return;
            _darkTex = MakeTex(new Color(0.04f, 0.07f, 0.13f, 0.90f));
            _cardTex = MakeTex(new Color(0.08f, 0.13f, 0.22f, 0.92f));
            _btnTex = MakeTex(new Color(0.13f, 0.20f, 0.31f, 0.94f));
            _activeBtnTex = MakeTex(new Color(0.10f, 0.58f, 0.82f, 0.98f));
            _amberBtnTex = MakeTex(new Color(0.86f, 0.44f, 0.08f, 0.98f));
            _whiteTex = MakeTex(Color.white);

            _panelStyle = new GUIStyle(GUI.skin.box) { normal = { background = _darkTex }, padding = new RectOffset(9, 9, 8, 8) };
            _cardStyle = new GUIStyle(GUI.skin.box) { normal = { background = _cardTex }, padding = new RectOffset(7, 7, 5, 5) };
            _headerStyle = new GUIStyle(GUI.skin.label) { fontSize = 12, fontStyle = FontStyle.Bold, wordWrap = true, normal = { textColor = new Color(0.55f, 0.92f, 1f) } };
            _subHeaderStyle = new GUIStyle(GUI.skin.label) { fontSize = 10, fontStyle = FontStyle.Bold, wordWrap = true, normal = { textColor = new Color(0.95f, 0.86f, 0.52f) } };
            _labelStyle = new GUIStyle(GUI.skin.label) { fontSize = 10, wordWrap = true, normal = { textColor = new Color(0.92f, 0.95f, 0.99f) } };
            _smallStyle = new GUIStyle(GUI.skin.label) { fontSize = 9, wordWrap = true, normal = { textColor = new Color(0.72f, 0.81f, 0.90f) } };
            _buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = 10, padding = new RectOffset(4, 4, 2, 2), normal = { background = _btnTex, textColor = Color.white }, hover = { background = _activeBtnTex, textColor = Color.white } };
            _activeBtnStyle = new GUIStyle(_buttonStyle) { fontStyle = FontStyle.Bold, normal = { background = _activeBtnTex, textColor = Color.white } };
            _amberBtnStyle = new GUIStyle(_buttonStyle) { fontStyle = FontStyle.Bold, normal = { background = _amberBtnTex, textColor = Color.white } };
        }

        private static Texture2D MakeTex(Color c) { var t = new Texture2D(1, 1); t.SetPixel(0, 0, c); t.Apply(); return t; }

        // Adaptive scaling on BOTH width and height so panels never clip off-screen on any Retina or windowed aspect ratio
        private static float GetUiScale()
        {
            return Mathf.Clamp(Mathf.Min(Screen.height / 820f, Screen.width / 1380f), 0.85f, 1.95f);
        }

        void OnGUI()
        {
            if (!_showHud) return;
            EnsureGuiStyles();

            float uiScale = GetUiScale();
            Matrix4x4 prevMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(uiScale, uiScale, 1f));
            float viewW = Screen.width / uiScale;
            float viewH = Screen.height / uiScale;

            const float leftW = 296f;
            GUILayout.BeginArea(new Rect(10, 10, leftW, viewH - 20), _panelStyle);
            _leftScroll = GUILayout.BeginScrollView(_leftScroll, false, false);

            GUILayout.Label("CRYOSPLAT v0.7 · Sculpted AO 3DGS + MedGemma 2", _headerStyle);

            // Dataset switcher
            if (_availablePrefixes.Count > 1)
            {
                GUILayout.BeginHorizontal();
                for (int i = 0; i < _availablePrefixes.Count; i++)
                {
                    if (GUILayout.Button(_availableLabels[i], _activeDatasetIdx == i ? _activeBtnStyle : _buttonStyle, GUILayout.Height(20), GUILayout.ExpandWidth(true)))
                        LoadDataset(i);
                }
                GUILayout.EndHorizontal();
            }

            // Specimen & Tissue Context Card
            if (_manifest != null && _manifest.specimen_context != null)
            {
                var ctx = _manifest.specimen_context;
                GUILayout.Space(4);
                GUILayout.BeginVertical(_cardStyle);
                GUILayout.Label($"SPECIMEN: {ctx.short_title}", _subHeaderStyle);
                GUILayout.Label($"Organism: {ctx.organism}", _smallStyle);
                GUILayout.Label($"Tissue / Sample: {ctx.tissue_type}", _smallStyle);
                GUILayout.Label($"Prep: {ctx.preparation}", _smallStyle);
                GUILayout.Label(ctx.what_you_see, _smallStyle);
                GUILayout.Label(
                    $"CZI {_manifest.source_dataset_id} · {_splatCount:N0} splats · {_manifest.voxel_spacing_angstrom:F1} Å/vox · {_manifest.unity_bounds_xyz[0]*10:F0}×{_manifest.unity_bounds_xyz[1]*10:F0}×{_manifest.unity_bounds_xyz[2]*10:F0} nm",
                    _smallStyle
                );
                GUILayout.EndVertical();

                // Color-Swatched Biological Legend
                GUILayout.Space(4);
                if (GUILayout.Button(_showLegend ? "▾ Biological Legend (Annotated vs Dark Matter)" : "▸ Biological Legend", _buttonStyle, GUILayout.Height(19)))
                    _showLegend = !_showLegend;

                if (_showLegend && ctx.legend != null)
                {
                    GUILayout.BeginVertical(_cardStyle);
                    foreach (var item in ctx.legend)
                    {
                        GUILayout.BeginHorizontal();
                        Color swCol = (item.color != null && item.color.Length >= 3)
                            ? new Color(item.color[0], item.color[1], item.color[2], 1f)
                            : Color.white;
                        Rect r = GUILayoutUtility.GetRect(11, 11, GUILayout.Width(11), GUILayout.Height(11));
                        r.y += 3f;
                        Color prevCol = GUI.color;
                        GUI.color = swCol;
                        GUI.DrawTexture(r, _whiteTex);
                        GUI.color = prevCol;

                        string countStr = item.count > 0 ? $" ({item.count})" : "";
                        GUILayout.Label($"<b>{item.name}{countStr}</b> — {item.detail}", _smallStyle);
                        GUILayout.EndHorizontal();
                    }
                    GUILayout.EndVertical();
                }
            }

            // Dark Matter Hunter Quick Actions
            GUILayout.Space(5);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Hunt Next Mystery [U]", _amberBtnStyle, GUILayout.Height(23), GUILayout.ExpandWidth(true)))
                FocusNextDarkMatterCandidate();
            if (GUILayout.Button("Next Annotated [F]", _buttonStyle, GUILayout.Height(23), GUILayout.ExpandWidth(true)))
                FocusNextGroundTruthParticle();
            GUILayout.EndHorizontal();

            // PDB Overlay Mode
            GUILayout.Space(4);
            GUILayout.Label("PDB Overlay [P] (All Annotated Complexes)", _labelStyle);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < OverlayModeNames.Length; i++)
            {
                if (GUILayout.Button(OverlayModeNames[i], pdbOverlayMode == i ? _activeBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                    pdbOverlayMode = i;
            }
            GUILayout.EndHorizontal();

            // Transfer Function Modes (1-6)
            GUILayout.Space(4);
            GUILayout.Label("Transfer Function (Keys 1–6)", _labelStyle);
            for (int i = 0; i < ColorModeNames.Length; i += 2)
            {
                GUILayout.BeginHorizontal();
                GUIStyle sA = (colorMode == i) ? (i == 5 ? _amberBtnStyle : _activeBtnStyle) : _buttonStyle;
                if (GUILayout.Button(ColorModeNames[i], sA, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                    colorMode = i;
                if (i + 1 < ColorModeNames.Length)
                {
                    GUIStyle sB = (colorMode == i + 1) ? (i + 1 == 5 ? _amberBtnStyle : _activeBtnStyle) : _buttonStyle;
                    if (GUILayout.Button(ColorModeNames[i + 1], sB, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                        colorMode = i + 1;
                }
                GUILayout.EndHorizontal();
            }

            // Render Style [G]: Sculpted AO vs Translucent Glass vs Legacy Soft A/B
            GUILayout.Space(4);
            GUILayout.Label("Surface Style [G] (ChimeraX AO vs Soft Cloud)", _labelStyle);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < RenderStyleNames.Length; i++)
            {
                if (GUILayout.Button(RenderStyleNames[i], renderStyle == i ? _activeBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                    renderStyle = i;
            }
            GUILayout.EndHorizontal();

            // Sliders
            GUILayout.Space(4);
            GUILayout.Label($"Density Min: {densityMin:F2}  |  3D Shading: {shadingStrength:F2}", _smallStyle);
            GUILayout.BeginHorizontal();
            densityMin = GUILayout.HorizontalSlider(densityMin, 0.05f, 0.85f);
            shadingStrength = GUILayout.HorizontalSlider(shadingStrength, 0.0f, 1.0f);
            GUILayout.EndHorizontal();

            GUILayout.Label($"3D AO Depth: {aoStrength:F2}  |  Depth Cue: {depthCue:F2}", _smallStyle);
            GUILayout.BeginHorizontal();
            aoStrength = GUILayout.HorizontalSlider(aoStrength, 0.0f, 1.5f);
            depthCue = GUILayout.HorizontalSlider(depthCue, 0.0f, 1.0f);
            GUILayout.EndHorizontal();

            GUILayout.Label($"Opacity: {opacityGain:F2}  |  Splat Scale: {scaleMultiplier:F2}x", _smallStyle);
            GUILayout.BeginHorizontal();
            opacityGain = GUILayout.HorizontalSlider(opacityGain, 0.1f, 3.0f);
            scaleMultiplier = GUILayout.HorizontalSlider(scaleMultiplier, 0.25f, 2.2f);
            GUILayout.EndHorizontal();

            GUILayout.Label($"Ice-Noise Coherence Filter: {coherenceMin:F2}", _smallStyle);
            coherenceMin = GUILayout.HorizontalSlider(coherenceMin, 0.0f, 0.75f);

            GUILayout.Space(4);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button(useR2Radiative ? "✓ R2 Radiative [R]" : "  R2 Radiative [R]", useR2Radiative ? _activeBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                useR2Radiative = !useR2Radiative;
            if (GUILayout.Button(enableZSlab ? "✓ Z-Slice Slab" : "  Z-Slice Slab", enableZSlab ? _activeBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                enableZSlab = !enableZSlab;
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button(showDarkMatterBeacons ? "✓ Dark Matter Rings" : "  Dark Matter Rings", showDarkMatterBeacons ? _amberBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                showDarkMatterBeacons = !showDarkMatterBeacons;
            if (GUILayout.Button(showBoundingBox ? "✓ Bounds Box" : "  Bounds Box", showBoundingBox ? _activeBtnStyle : _buttonStyle, GUILayout.Height(19), GUILayout.ExpandWidth(true)))
                showBoundingBox = !showBoundingBox;
            GUILayout.EndHorizontal();

            if (enableZSlab && _manifest != null)
            {
                GUILayout.Label($"Z={slabCenterZ:F2} · Thick={slabThicknessZ * _volZ * _manifest.nm_per_voxel:F0} nm", _smallStyle);
                slabCenterZ = GUILayout.HorizontalSlider(slabCenterZ, 0f, 1f);
                slabThicknessZ = GUILayout.HorizontalSlider(slabThicknessZ, 0.06f, 0.9f);
            }

            GUILayout.Space(5);
            GUILayout.BeginVertical(_cardStyle);
            GUILayout.Label("MEDGEMMA 2 · NATURAL-LANGUAGE STEER", _subHeaderStyle);
            GUILayout.BeginHorizontal();
            GUI.SetNextControlName("NliPromptField");
            _nliPrompt = GUILayout.TextField(_nliPrompt, GUILayout.Height(20), GUILayout.ExpandWidth(true));
            GUI.enabled = !_isSteeringNli;
            if (GUILayout.Button(_isSteeringNli ? "..." : "Go", _activeBtnStyle, GUILayout.Width(34), GUILayout.Height(20)))
            {
                GUI.FocusControl(null);
                _isTypingNli = false;
                StartCoroutine(SteerSceneWithMedGemma(_nliPrompt));
            }
            GUI.enabled = true;
            GUILayout.EndHorizontal();

            // Enter key inside prompt submits cleanly
            bool focusedNli = GUI.GetNameOfFocusedControl() == "NliPromptField";
            _isTypingNli = focusedNli;
            if (focusedNli && Event.current.type == EventType.KeyDown && (Event.current.keyCode == KeyCode.Return || Event.current.keyCode == KeyCode.KeypadEnter))
            {
                Event.current.Use();
                GUI.FocusControl(null);
                _isTypingNli = false;
                StartCoroutine(SteerSceneWithMedGemma(_nliPrompt));
            }

            GUI.enabled = !_isSteeringNli;
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Cristae Magma", _buttonStyle, GUILayout.Height(17), GUILayout.ExpandWidth(true)))
            {
                _nliPrompt = "Switch to Hybrid CTF-3DGS, Magma mode, hide PDBs, and focus DM-01";
                StartCoroutine(SteerSceneWithMedGemma(_nliPrompt));
            }
            if (GUILayout.Button("Hunt Mito DM", _buttonStyle, GUILayout.Height(17), GUILayout.ExpandWidth(true)))
            {
                _nliPrompt = "Dark Matter mode, show Dark Matter beacons, and focus DM-01";
                StartCoroutine(SteerSceneWithMedGemma(_nliPrompt));
            }
            if (GUILayout.Button("Thin Z-Slab", _buttonStyle, GUILayout.Height(17), GUILayout.ExpandWidth(true)))
            {
                _nliPrompt = "Enable Z-slice slab at center 0.5 thickness 0.22 in Cryo Ice mode";
                StartCoroutine(SteerSceneWithMedGemma(_nliPrompt));
            }
            GUILayout.EndHorizontal();
            GUI.enabled = true;
            GUILayout.Label(_nliStatus, _smallStyle);
            GUILayout.EndVertical();

            GUILayout.Space(4);
            GUILayout.Label($"Citizen Discoveries Tagged: {_citizenPicks.Count}", _labelStyle);
            if (GUILayout.Button("Export Discoveries -> CZI Copick JSON", _activeBtnStyle, GUILayout.Height(21)))
                ExportCopickLocalAndBridge();
            if (!string.IsNullOrEmpty(_exportStatus)) GUILayout.Label(_exportStatus, _smallStyle);

            GUILayout.Space(3);
            GUILayout.Label(_bridgeStatus, _smallStyle);
            GUILayout.Label("Drag=Orbit · Right=Pan · Scroll/+/-=Zoom · WASD/QE · Shift+Click=Pick · G=Sculpt/Soft · B=WBP/RawTilt · U=Mystery · H=HUD", _smallStyle);
#if !UNITY_EDITOR
            GUILayout.Space(4);
            if (GUILayout.Button("Quit CryoSplat", _buttonStyle, GUILayout.Height(19))) Application.Quit();
#endif
            GUILayout.EndScrollView();
            GUILayout.EndArea();

            // Right Inspector Panel: Live 3-Plane Orthogonal Cryo-ET Slices + Dark Matter Hypotheses + Tagging
            if (_hasSelection)
            {
                const float rightW = 294f;
                GUILayout.BeginArea(new Rect(viewW - rightW - 10, 10, rightW, viewH - 20), _panelStyle);
                _rightScroll = GUILayout.BeginScrollView(_rightScroll, false, false);

                string title = _selDarkMatter != null
                    ? $"DARK MATTER CANDIDATE {_selDarkMatter.id}"
                    : "3D Selection & Orthogonal Slices";
                GUILayout.Label(title, _headerStyle);

                GUILayout.Label(
                    $"Orig: ({_selectedOrigAngstrom.x:F0}, {_selectedOrigAngstrom.y:F0}, {_selectedOrigAngstrom.z:F0}) Å\n" +
                    $"Est. Diameter: ~{_selEstDiamNm:F1} nm · Rel. Density={_selDensity:F2}\n" +
                    $"Morphology: Sheet={_selPlanarity:F2} · Tube={_selLinearity:F2} · Glob={_selSphericity:F2}",
                    _smallStyle
                );

                if (_selDarkMatter != null)
                {
                    GUILayout.BeginVertical(_cardStyle);
                    GUILayout.Label($"Compartment: {_selDarkMatter.compartment_clue}", _subHeaderStyle);
                    string xvalLine = !string.IsNullOrEmpty(_selDarkMatter.consensus)
                        ? $" · Z/XY={_selDarkMatter.z_xy_ratio:F2} · Comp D={_selDarkMatter.companion_density:F2}"
                        : "";
                    GUILayout.Label($"Volume: {_selDarkMatter.volume_nm3:F0} nm³ · Peak D={_selDarkMatter.peak_density:F2}{xvalLine}", _smallStyle);
                    GUILayout.Label($"Plausible IDs: {_selDarkMatter.hypotheses}", _labelStyle);
                    GUILayout.EndVertical();
                }
                else if (!string.IsNullOrEmpty(_selNearestGt))
                {
                    GUILayout.Label($"Annotated CZI Ref: {_selNearestGt}", _subHeaderStyle);
                }

                GUILayout.Space(4);
                GUILayout.BeginHorizontal();
                DrawSliceBox("XY Slice", _sliceXY, 84);
                DrawSliceBox("XZ Slice", _sliceXZ, 84);
                DrawSliceBox("YZ Slice", _sliceYZ, 84);
                GUILayout.EndHorizontal();

                GUILayout.Space(5);
                GUILayout.Label("Tag & Classify Citizen-Science Pick:", _labelStyle);
                for (int i = 0; i < PickableClasses.Length; i += 2)
                {
                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button($"+ {PickableClasses[i]}", _activePickClassIdx == i ? _activeBtnStyle : _buttonStyle, GUILayout.Height(18), GUILayout.ExpandWidth(true)))
                    {
                        _activePickClassIdx = i;
                        DropCitizenPick(PickableClasses[i]);
                    }
                    if (i + 1 < PickableClasses.Length)
                    {
                        if (GUILayout.Button($"+ {PickableClasses[i + 1]}", _activePickClassIdx == i + 1 ? _activeBtnStyle : _buttonStyle, GUILayout.Height(18), GUILayout.ExpandWidth(true)))
                        {
                            _activePickClassIdx = i + 1;
                            DropCitizenPick(PickableClasses[i + 1]);
                        }
                    }
                    GUILayout.EndHorizontal();
                }

                GUILayout.Space(5);
                GUI.enabled = !_isQueryingBridge;
                if (GUILayout.Button(_isQueryingBridge ? "Asking MedGemma 2 (MLX)..." : "Analyze XY+XZ+YZ with MedGemma 2 (MLX)", _activeBtnStyle, GUILayout.Height(22)))
                    StartCoroutine(QueryMedGemmaSelectedPick());
                GUI.enabled = true;

                GUILayout.Space(4);
                GUILayout.Label(_medGemmaResponse, _smallStyle);

                GUILayout.Space(4);
                if (GUILayout.Button("Close Inspector", _buttonStyle, GUILayout.Height(18)))
                    CloseSelection();

                GUILayout.EndScrollView();
                GUILayout.EndArea();
            }

            GUI.matrix = prevMatrix;
        }

        private void DrawSliceBox(string title, Texture2D tex, float size)
        {
            GUILayout.BeginVertical(GUILayout.Width(size + 4));
            GUILayout.Label(title, _smallStyle);
            if (tex != null)
            {
                Rect r = GUILayoutUtility.GetRect(size, size, GUILayout.Width(size), GUILayout.Height(size));
                GUI.DrawTexture(r, tex, ScaleMode.StretchToFill);
            }
            GUILayout.EndVertical();
        }
    }

    public class MoleculeTintMeta : MonoBehaviour
    {
        public string matKey;
        public Color colA;
        public Color colB;
    }
}
