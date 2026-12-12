"""Run extracted viewer methods against an in-process fake, never a live bridge."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

viewer = Path(__file__).resolve().parents[2]/'unity/Assets/CryoSplat/Scripts/CryoSplatExplorer.cs'
src = viewer.read_text()
def part(a,b):
    start = src.index(a)
    return src[start:src.index(b,start)]

assert 'ActivateAnnotations(prefix);' in part('public void LoadDataset','private GameObject ResolvePrefab')
assert '_citizenPicks.Clear()' not in src

code = r'''
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using System.Linq;
record struct Vector3(float x,float y,float z);
class Transform {
    public GameObject gameObject;
    public Transform parent;
    public void SetParent(Transform t,bool world){parent=t;}
}
class GameObject {
    public bool active;
    public Transform transform;
    public GameObject(string name){transform=new Transform{gameObject=this};}
    public void SetActive(bool v){active=v;}
}
static class Application {
    public static string dataPath=Path.GetFullPath("sandbox/project/unity/Assets");
    public static string persistentDataPath=Path.GetFullPath("sandbox/store");
}
class Debug { public static void LogError(string msg){} }
class Manifest {
    public string run_name="run A";
    public float voxel_spacing_angstrom=1.375f;
    public class Context { public string short_title="",tissue_type=""; }
    public Context specimen_context=new();
}
class Texture { public byte[] EncodeToPNG()=>new byte[]{0}; }
class DarkMatterCandidate {
    public string id="",compartment_clue="",hypotheses="";
    public float diameter_nm=0,volume_nm3=0;
}
class Fake {
    public int calls;
    public TaskCompletionSource<HttpResponseMessage> pending;
    public Task<HttpResponseMessage> PostAsync(string address,StringContent data){
        calls++;
        pending=new();
        return pending.Task;
    }
    public void Complete(){pending.SetResult(new HttpResponseMessage{Content=new StringContent("{}")});}
}
class JsonUtility { public static T FromJson<T>(string text) where T:new()=>new T(); }
class Viewer {
    class BridgeAnalysisResp { public string source="fake",analysis="current"; public float generation_tps=1,elapsed_s=1; }
    Fake LocalHttp=new();
    string bridgeBaseUrl="disabled",_bridgeStatus="",_medGemmaResponse="",_selNearestGt="";
    Manifest _manifest=new();
    List<string> _availableLabels=new();
    int _activeDatasetIdx=0;
    Vector3 _selectedOrigAngstrom=new(1.25f,-4.75f,0.5f);
    Transform transform=new();
    object _volume=new();
    Texture _sliceXY=new(),_sliceXZ=new(),_sliceYZ=new();
    DarkMatterCandidate _selDarkMatter;
    bool _hasSelection,_isQueryingBridge;
    float _selDensity=0,_selPlanarity=0,_selLinearity=0,_selSphericity=0,_selEstDiamNm=0;
'''
code+=part('public class CitizenPick','    /// <summary>')
code+=part('private sealed class AnnotationLayer','private LineRenderer _bboxLine')
code+=part('private void ExportCopickLocalAndBridge','private IEnumerator ProbeBridgeHealth')
code+=part('private IEnumerator QueryMedGemmaSelectedPick','private IEnumerator SteerSceneWithMedGemma')
code+=part('private static string EscapeJson','private void GetClipBounds')
code+='void Select(){'+part('private void SelectPosition','_selectedUnityPos = localPos;').split('{',1)[1]+'}'
code+=r'''
    static void Check(bool ok,string label){if(!ok)throw new Exception(label);}
    static void Main(){new Viewer().Run();}
    void Run(){
        CultureInfo.CurrentCulture=new CultureInfo("de-DE");
        ActivateAnnotations("A");
        var root=_citizenRoot;
        _exportStatus="pending";
        _citizenPicks.Add(new CitizenPick{className="test",origAngstrom=_selectedOrigAngstrom});
        Select();
        var stale=QueryMedGemmaSelectedPick();
        Check(stale.MoveNext(),"delayed request");
        ActivateAnnotations("B");
        Check(_citizenPicks.Count==0 && _exportStatus=="" && !root.gameObject.active,"B isolated");
        _citizenPicks.Add(new CitizenPick{className="other"});
        ActivateAnnotations("A");
        Select();
        LocalHttp.Complete();
        Check(!stale.MoveNext() && !_isQueryingBridge && _medGemmaResponse=="","late A-B-A");
        Check(root==_citizenRoot && root.gameObject.active && root.parent==transform,"marker restored");
        Check(_citizenPicks.Single().className=="test" && _exportStatus=="pending","tags restored");
        var old=QueryMedGemmaSelectedPick();
        Check(old.MoveNext(),"same dataset request");
        Select();
        LocalHttp.Complete();
        Check(!old.MoveNext() && _medGemmaResponse=="","old selection");
        var current=QueryMedGemmaSelectedPick();
        Check(current.MoveNext(),"fresh request");
        LocalHttp.Complete();
        Check(!current.MoveNext() && _medGemmaResponse.EndsWith("current"),"current reply");
        CloseSelection();
        Select();
        _volume=null;
        ExportCopickLocalAndBridge();
        ExportCopickLocalAndBridge();
        string[] files=Directory.GetFiles("sandbox","*.json",SearchOption.AllDirectories);
        Check(files.Length==2,"rapid exports");
        var ids=new HashSet<string>();
        foreach(var path in files){
            using var doc=JsonDocument.Parse(File.ReadAllBytes(path));
            var json=doc.RootElement;
            Check(ids.Add(json.GetProperty("session_id").GetString()),"session collision");
            Check(!json.GetProperty("trust_orientation").GetBoolean(),"identity placeholder");
            Check(json.GetProperty("voxel_spacing").GetDouble()==1.375,"locale");
            Check(json.GetProperty("points")[0].GetProperty("location").GetProperty("y").GetDouble()==-4.75,"coordinate");
        }
        _manifest.run_name="../invalid";
        ExportCopickLocalAndBridge();
        Check(_exportStatus.Contains("incomplete") && _citizenPicks.Count==1,"failure recovery");
        ActivateAnnotations("B");
        Check(_citizenPicks.Single().className=="other","independent B");
        Console.WriteLine("PASS annotation isolation, A-B-A, delayed replies, rapid exports, locale and failure recovery");
    }
}
'''
with TemporaryDirectory() as tmp:
    d=Path(tmp)
    (d/'Test.cs').write_text(code)
    (d/'Test.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework><OutputType>Exe</OutputType><NuGetAudit>false</NuGetAudit></PropertyGroup></Project>')
    subprocess.run(['dotnet','run','-c','Release'],cwd=d,check=True)
