"""Compare old and current overlay loops with counted material doubles, no Unity required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

root=Path(__file__).resolve().parents[2]
path=Path('unity/Assets/CryoSplat/Scripts/CryoSplatExplorer.cs')
old=subprocess.check_output(['git','show',f'4b0a3bfbf848f2f93d63f0dbf7e452e3a0484f98:{path}'],cwd=root,text=True)
new=(root/path).read_text()
sizes=[len(p.read_text().splitlines()) for p in sorted((root/'data/czi_10301/annotations').glob('*.ndjson'))]
assert len(sizes)==2 and min(sizes)>0
def section(src,start,end):
    i=src.index(start)
    return src[i:src.index(end,i)]
stub='''
using System;
using System.Collections.Generic;
using System.Linq;
record struct Color(float r,float a) {
    public static Color operator *(Color c,float k)=>new(c.r*k,c.a*k);
}
class Material {
    public static int created, released;
    public int template;
    public bool enableInstancing;
    public Color tint, emission;
    public float smooth;
    public string keyword;
    public Material(int id){template=id;}
    public Material(Material src){created++;template=src.template;}
    public void SetColor(string k,Color c){if(k=="_BaseColor")tint=c;else emission=c;}
    public void SetFloat(string k,float v){smooth=v;}
    public void EnableKeyword(string k){keyword=k;}
    public bool Same(Material m)=>template==m.template && enableInstancing==m.enableInstancing &&
        tint==m.tint && emission==m.emission && smooth==m.smooth && keyword==m.keyword;
}
class Renderer {public Material sharedMaterial;}
class MoleculeTintMeta {
    public string matKey;
    public Color colA,colB;
    public Renderer[] renderers={new(),new()};
    public T[] GetComponentsInChildren<T>(bool all)=>renderers.Cast<T>().ToArray();
}
class Root {
    public MoleculeTintMeta[] children;
    public bool active;
    public Root gameObject=>this;
    public void SetActive(bool on){active=on;}
    public T[] GetComponentsInChildren<T>(bool all)=>children.Cast<T>().ToArray();
}
class Common {
    protected Material moleculeGhostTemplate=new(1),moleculeLitTemplate=new(2);
    public int pdbOverlayMode;
    protected int _appliedOverlayMode=-1;
    public Root _gtRoot=new();
    protected void Destroy(Material m){Material.released++;}
}
'''
for name,src in [('Before',old),('After',new)]:
    stub+='class '+name+' : Common {\n'
    if name=='After':
        stub+=section(src,'private readonly Dictionary<(string, int, int), Material>','private Transform _gtRoot;').replace('private void ReleaseMarkerMaterials','public void ReleaseMarkerMaterials')
    stub+=section(src,'private void ApplyOverlayMode()', 'private void CreateBoundingBoxVisual()').replace('private void ApplyOverlayMode','public void ApplyOverlayMode')+'}\n'
stub+='''
class Test {
    static void Main(string[] counts) {
        var before=new Before();
        var after=new After();
        foreach(var viewer in new Common[]{before,after}){
            viewer._gtRoot.children=counts.SelectMany((n,i)=>Enumerable.Range(0,int.Parse(n)).Select(j=>
                new MoleculeTintMeta{matKey="class"+i,colA=new Color(i+1,1),colB=new Color(i+3,1)})).ToArray();
        }
        int oldN=0,newN=0,compared=0;
        for(int k=0;k<100;k++){
            before.pdbOverlayMode=after.pdbOverlayMode=k%2+1;
            Material.created=0;
            before.ApplyOverlayMode();
            oldN+=Material.created;
            Material.created=0;
            after.ApplyOverlayMode();
            newN+=Material.created;
            for(int i=0;i<before._gtRoot.children.Length;i++)
                for(int slot=0;slot<2;slot++){
                    var a=before._gtRoot.children[i].renderers[slot].sharedMaterial;
                    var b=after._gtRoot.children[i].renderers[slot].sharedMaterial;
                    if(!a.Same(b))throw new Exception("material changed");
                    compared++;
                }
        }
        after.ReleaseMarkerMaterials();
        after.ReleaseMarkerMaterials();
        if(newN!=8 || Material.released!=newN || oldN!=400)throw new Exception("ownership");
        Console.WriteLine($"PASS {compared} assignments matched, {oldN} vs {newN} constructions, {Material.released} releases");
    }
}
'''
with TemporaryDirectory() as tmp:
    d=Path(tmp)
    (d/'Test.cs').write_text(stub)
    (d/'Test.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework><OutputType>Exe</OutputType><NuGetAudit>false</NuGetAudit></PropertyGroup></Project>')
    subprocess.run(['dotnet','run','-c','Release','--',*map(str,sizes)],cwd=d,check=True)
