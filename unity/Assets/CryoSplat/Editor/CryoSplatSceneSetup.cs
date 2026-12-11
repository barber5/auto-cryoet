using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace CryoSplat.Editor
{
    public static class CryoSplatSceneSetup
    {
        private static Material EnsureTemplateMaterial(string assetPath, string shaderName, Color color)
        {
            var mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
            if (mat == null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(assetPath));
                var sh = Shader.Find(shaderName);
                mat = new Material(sh);
                mat.SetColor("_BaseColor", color);
                AssetDatabase.CreateAsset(mat, assetPath);
            }
            return mat;
        }

        private static Material EnsureTransparentTemplateMaterial(string assetPath, Color color)
        {
            var mat = AssetDatabase.LoadAssetAtPath<Material>(assetPath);
            if (mat == null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(assetPath));
                var sh = Shader.Find("Universal Render Pipeline/Lit");
                mat = new Material(sh);
                mat.SetFloat("_Surface", 1f); // Transparent
                mat.SetFloat("_Blend", 0f);   // Alpha
                mat.SetFloat("_SrcBlend", (float)UnityEngine.Rendering.BlendMode.SrcAlpha);
                mat.SetFloat("_DstBlend", (float)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
                mat.SetFloat("_ZWrite", 0f);
                mat.SetColor("_BaseColor", color);
                mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                mat.renderQueue = (int)UnityEngine.Rendering.RenderQueue.Transparent - 10;
                AssetDatabase.CreateAsset(mat, assetPath);
            }
            return mat;
        }

        [MenuItem("CryoSplat/Setup Main Scene")]
        public static void SetupMainScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

            // Configure clean scientific dark camera
            var cam = Camera.main;
            if (cam != null)
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0.020f, 0.032f, 0.058f, 1f);
                cam.nearClipPlane = 0.05f;
                cam.farClipPlane = 500f;
                cam.transform.position = new Vector3(18f, 12f, -26f);
                cam.transform.LookAt(Vector3.zero);
            }

            // Tune directional light + cool scientific fill
            var lightObj = Object.FindAnyObjectByType<Light>();
            if (lightObj != null)
            {
                lightObj.intensity = 1.4f;
                lightObj.color = new Color(0.96f, 0.98f, 1.0f);
                lightObj.transform.rotation = Quaternion.Euler(42f, -35f, 0f);
            }

            var fillGo = new GameObject("Rim Fill Light");
            var fill = fillGo.AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.intensity = 0.55f;
            fill.color = new Color(0.45f, 0.78f, 1.0f);
            fillGo.transform.rotation = Quaternion.Euler(-25f, 145f, 0f);

            // Persist URP Lit/Ghost/Unlit template materials so Unity never strips them in standalone builds
            var litMat = EnsureTemplateMaterial("Assets/CryoSplat/Materials/MoleculeLitTemplate.mat", "Universal Render Pipeline/Lit", Color.white);
            var ghostMat = EnsureTransparentTemplateMaterial("Assets/CryoSplat/Materials/MoleculeGhostTemplate.mat", new Color(1f, 1f, 1f, 0.42f));
            var unlitMat = EnsureTemplateMaterial("Assets/CryoSplat/Materials/LineUnlitTemplate.mat", "Universal Render Pipeline/Unlit", new Color(0.24f, 0.72f, 0.95f, 0.5f));

            // Create CryoSplatExplorer root object and wire all shaders/materials directly
            var root = new GameObject("CryoSplatExplorer");
            var explorer = root.AddComponent<CryoSplatExplorer>();
            explorer.splatShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/CryoSplat/Shaders/CryoSplat.shader");
            explorer.sortCompute = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/CryoSplat/Shaders/SplatSort.compute");
            explorer.moleculeLitTemplate = litMat;
            explorer.moleculeGhostTemplate = ghostMat;
            explorer.lineUnlitTemplate = unlitMat;

            Directory.CreateDirectory("Assets/Scenes");
            string scenePath = "Assets/Scenes/CryoSplatMain.unity";
            EditorSceneManager.SaveScene(scene, scenePath);

            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(scenePath, true) };
            AssetDatabase.SaveAssets();
            Debug.Log($"[CryoSplat] Scene configured & saved at {scenePath}");
        }

        public static void BuildMacAppBatch()
        {
            string res = BuildMacApp();
            if (res.StartsWith("ERR:"))
            {
                EditorApplication.Exit(1);
            }
        }

        [MenuItem("CryoSplat/Build Native macOS App")]
        public static string BuildMacApp()
        {
            SetupMainScene();

            PlayerSettings.productName = "CryoSplat";
            PlayerSettings.companyName = "CryoSplat";
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1440;
            PlayerSettings.defaultScreenHeight = 900;
            PlayerSettings.resizableWindow = true;
            PlayerSettings.runInBackground = true;
            PlayerSettings.macRetinaSupport = true;

            string buildsDir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "Builds"));
            Directory.CreateDirectory(buildsDir);
            string appPath = Path.Combine(buildsDir, "CryoSplat.app");

            var options = new BuildPlayerOptions
            {
                scenes = new[] { "Assets/Scenes/CryoSplatMain.unity" },
                locationPathName = appPath,
                target = BuildTarget.StandaloneOSX,
                options = BuildOptions.None
            };

            BuildReport report = BuildPipeline.BuildPlayer(options);
            BuildSummary summary = report.summary;
            if (summary.result == BuildResult.Succeeded)
            {
                Debug.Log($"[CryoSplat] Native macOS build succeeded -> {appPath} ({summary.totalSize / (1024f * 1024f):F1} MB in {summary.totalTime.TotalSeconds:F1}s)");
                return $"OK:{appPath}";
            }
            else
            {
                string msg = $"Build failed: {summary.result} ({summary.totalErrors} errors)";
                Debug.LogError($"[CryoSplat] {msg}");
                return $"ERR:{msg}";
            }
        }
    }
}
