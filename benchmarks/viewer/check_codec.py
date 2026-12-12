"""Cross-check the actual C# loader against source bytes and external compressors."""
from pathlib import Path
import io, subprocess as sp, sys, tempfile, time, zlib, shutil, json, struct
from layouts import scene, transform
root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'scripts'))
from pack_splats import encode
scripts=root/'unity/Assets/CryoSplat/Scripts'
viewer=(scripts/'CryoSplatExplorer.cs').read_text()
struct_source=viewer[viewer.index('    [StructLayout'):viewer.index('    [Serializable]')]
test='''using System;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Diagnostics;
using CryoSplat;
''' + struct_source + '''
class Test {
    static void Main() {
        foreach (var path in Directory.GetFiles(".","*.bin")) {
            byte[] expected = File.ReadAllBytes(path);
            var count=expected.Length/96;
            foreach(var file in new[]{path,Path.ChangeExtension(path,"csz")}) {
                double[] timings = new double[7];
                long allocated=0;
                for(int i=-1;i<7;i++) {
                    long start=GC.GetAllocatedBytesForCurrentThread();
                    var sw=Stopwatch.StartNew();
                    var records=SplatReader.Load(file,count);
                    sw.Stop();
                    allocated=GC.GetAllocatedBytesForCurrentThread()-start;
                    if(i>=0) timings[i]=sw.Elapsed.TotalMilliseconds;
                    if(!MemoryMarshal.AsBytes(records.AsSpan()).SequenceEqual(expected)) throw new Exception(file);
                }
                Array.Sort(timings);
                if(count>=50000 || count==1256) Console.WriteLine($"{file} median-ms={timings[3]:F2} allocated={allocated}");
            }
        }
        foreach(var bad in Directory.GetFiles(".","bad*")) {
            try { SplatReader.Load(bad,4096); }
            catch(Exception e) when(e is InvalidDataException || e is IOException) {continue;}
            throw new Exception($"Accepted {bad}");
        }
        Console.WriteLine($"PASS {Directory.GetFiles(".", "*.bin").Length} pairs, {Directory.GetFiles(".", "bad*").Length} rejected");
    }
}
'''
def external(cmd,data):
    return len(sp.run(cmd.split(),input=data,stdout=sp.PIPE,check=True).stdout)
def run(d):
    (d/'Test.cs').write_text(test)
    shutil.copy(scripts/'SplatReader.cs',d)
    (d/'Test.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework><OutputType>Exe</OutputType><NuGetAudit>false</NuGetAudit></PropertyGroup></Project>')
    print('kind raw deflate zstd9 brotli9 xz6 shuffled-zstd9 rotated-zstd9 CSZ1 encode-ms modes',flush=True)
    cases=[(k,scene(k,n,873)) for k,n in [('noise',1),('smooth',4095),('duplicates',4096),('random',4097),('grid',55610),('flat',64150),('random2',64616),('noise2',65536)]]
    cases[-1]=('noise2',scene('noise',65536,873))
    # A display proxy using existing XYZ coordinates with constant marker attributes.
    points=bytearray()
    for path in sorted((root/'data/czi_10301/annotations').glob('*.ndjson')):
        for line in path.read_text().splitlines():
            pos=json.loads(line)['location']
            points.extend(struct.pack('<24f',pos['x'],pos['y'],pos['z'],1,1,1,1,1,0,0,0,1,0,0,1,0,0,0,1,0,1,1,0,0))
    cases.append(('points',bytes(points)))
    cases.append(('mixed',b''.join(scene(k,4096,11) for k in ('random','noise','duplicates','smooth'))+bytes(96)))
    cases.extend((f'file{i}',Path(p).read_bytes()) for i,p in enumerate(sys.argv[1:]))
    for kind,data in cases:
        packed=io.BytesIO()
        start=time.perf_counter()
        choices=encode(io.BytesIO(data),packed)
        ms=(time.perf_counter()-start)*1000
        blob=packed.getvalue()
        (d/(kind+'.bin')).write_bytes(data)
        (d/(kind+'.csz')).write_bytes(blob)
        if kind=='mixed':
            if not all(choices): raise ValueError('Not all modes exercised')
        if kind=='duplicates':
            for i,bad in enumerate([blob[:-1],blob+b'x',b'junk'+blob[4:],blob[:8]+bytes(32)+blob[40:],
                       blob[:40]+b'\xff'+blob[41:],blob[:41]+bytes(4)+blob[45:],blob[:4]+struct.pack('<I',4097)+blob[8:],
                       blob[:45]+bytes(len(blob)-45)]):
                (d/f'bad{i}.csz').write_bytes(bad)
        if len(data)>=50000*96 or kind=='points' or kind.startswith('file'):
            print(kind,len(data),len(zlib.compress(data)),external('zstd -q -9 -c',data),
                external('brotli -q 9 -c',data),external('xz -6 -c',data),
                external('zstd -q -9 -c',transform(data,'fbr','none')),
                external('zstd -q -9 -c',transform(data,'bfr','rotate')),len(blob),round(ms),choices,flush=True)
    (d/'bad.partial').write_bytes(b'x'*97)
    sp.run(['dotnet','run','-c','Release'],cwd=d,check=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
