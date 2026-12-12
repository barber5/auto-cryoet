"""Compare actual explorer slice methods to the original with tiny Unity value stubs."""
from pathlib import Path
import subprocess, tempfile, shutil
root = Path(__file__).resolve().parents[2]
src = Path("unity/Assets/CryoSplat/Scripts/CryoSplatExplorer.cs")
original = subprocess.check_output(["git","show",f"4b0a3bfbf848f2f93d63f0dbf7e452e3a0484f98:{src}"],cwd=root,text=True)
current = (root/src).read_text()
def methods(s):
    return s[s.index("        private void UpdateOrthogonalSliceTextures"):s.index("        private void DropCitizenPick")]
stub = """
using System;
using System.IO;
using CryoSplat;
using Mathf = System.Math;
record struct Vector3(int x,int y,int z);
record struct Color32(byte r,byte g,byte b,byte a);
class Texture {
    public Color32[] pixels;
    public void SetPixels32(Color32[] a) => pixels = (Color32[])a.Clone();
    public void Apply(bool unused) {}
}
class Test {
    const int SliceCropSize = 96;
    int _volX, _volY, _volZ;
    Texture _sliceXY=new(), _sliceXZ=new(), _sliceYZ=new();
    Vector3 UnityPosToSubvolVoxel(Vector3 p) => p;
    public Color32[][] Run(Vector3 p) {
        UpdateOrthogonalSliceTextures(p);
        return new[]{_sliceXY.pixels,_sliceXZ.pixels,_sliceYZ.pixels};
    }
"""
main = """
class Program {
    static void Main(){
        var random = new Random(807);
        string path = Path.GetTempFileName();
        int count=0;
        try {
            foreach(var (x,y,z) in new[]{(3,2,1),(95,97,96),(224,224,144)}){
                var bytes = new byte[x*y*z];
                random.NextBytes(bytes);
                File.WriteAllBytes(path,bytes);
                var a = new Original(x,y,z,bytes);
                using var v = new SliceVolume(path,x,y,z);
                var b = new Current(x,y,z,v);
                for (int i=0;i<50;i++){
                    int Next(int n) => i switch {0=>0,1=>n-1,2=>n/2,_=>random.Next(-20,n+20)};
                    var p = new Vector3(Next(x),Next(y),Next(z));
                    var before=a.Run(p);
                    var after=b.Run(p);
                    for(int j=0;j<3;j++){
                        if(!before[j].AsSpan().SequenceEqual(after[j])) throw new Exception($"Pixel mismatch {p} plane {j}");
                        count+=before[j].Length;
                    }
                }
            }
            Console.WriteLine($"PASS: {count} RGBA pixels identical");
        } finally { File.Delete(path); }
    }
}
"""
def build(name,source,fields,typ,field):
    code = stub[stub.index('class Test'):].replace('class Test','class '+name)
    code += fields + f' public {name}(int x,int y,int z,{typ} a) {{_volX=x;_volY=y;_volZ=z;{field}=a;}}'
    return code + methods(source).replace('Mathf.RoundToInt','').replace('Debug.LogWarning','Console.WriteLine')+'}\n'
code = stub[:stub.index('class Test')]
code += build('Original',original,'byte[] _rawVolumeU8;', 'byte[]','_rawVolumeU8')
fields = '\n'.join(l for l in current.splitlines() if 'private SliceVolume _volume;' in l or 'private readonly Color32[]' in l)
code += build('Current',current,fields,'SliceVolume','_volume') + main
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d/'Test.cs').write_text(code)
    shutil.copy((root/src).with_name('SliceVolume.cs'),d)
    (d/'Test.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework><OutputType>Exe</OutputType><NuGetAudit>false</NuGetAudit></PropertyGroup></Project>')
    subprocess.run(['dotnet','run','-c','Release'],cwd=d,check=True)
