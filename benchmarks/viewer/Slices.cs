using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Diagnostics;
using CryoSplat;

class Slices
{
    const int N = SliceVolume.Size;
    static void Main()
    {
        string path = Path.GetTempFileName();
        try
        {
            foreach (var (w,h,d) in new[]{(1,1,1),(17,53,101),(96,96,96),(224,224,144),(512,512,512)})
                Test(path,w,h,d);
            foreach (var xyz in new[]{(0,1,1),(1,1,1),(512,512,513)})
            {
                try { using var bad = new SliceVolume(path,xyz.Item1,xyz.Item2,xyz.Item3); }
                catch (InvalidDataException) { continue; }
                throw new Exception("Accepted invalid size");
            }
            Console.WriteLine("PASS: all bytes, boundaries and invalid lengths");
        }
        finally { File.Delete(path); }
    }

    static void Test(string path,int w,int h,int d)
    {
        var rand = new Random(601);
        using (var output = File.Create(path))
        {
            byte[] plane = new byte[w*h];
            for(int z=0;z<d;z++){ rand.NextBytes(plane); output.Write(plane); }
        }
        var watch = Stopwatch.StartNew();
        long before = GC.GetAllocatedBytesForCurrentThread();
        var full = File.ReadAllBytes(path);
        long eager = GC.GetAllocatedBytesForCurrentThread()-before;
        double load = watch.Elapsed.TotalMilliseconds;
        before = GC.GetAllocatedBytesForCurrentThread();
        using var volume = new SliceVolume(path,w,h,d);
        long allocated = GC.GetAllocatedBytesForCurrentThread()-before;
        using var map = MemoryMappedFile.CreateFromFile(path,FileMode.Open,null,0,MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0,0,MemoryMappedFileAccess.Read);
        var expected = new byte[3*N*N];
        var mapped = new byte[3*N*N];
        double[][] samples = {new double[51],new double[51],new double[51]};
        for (int i=-4;i<51;i++)
        {
            int centre(int limit) => i switch {-4=>0,-3=>limit-1,-2=>limit/2,_=>rand.Next(limit)};
            int x=centre(w), y=centre(h), z=centre(d);
            void Direct(bool useMap)
            {
                byte[] dest = useMap ? mapped : expected;
                byte At(int a,int b,int c)
                {
                    if (a<0||b<0||c<0||a>=w||b>=h||c>=d) return 0;
                    int offset = (c*h+b)*w+a;
                    return useMap ? view.ReadByte(offset) : full[offset];
                }
                for(int k=0;k<N*N;k++)
                {
                    int u=k%N-N/2,v=k/N-N/2;
                    dest[k]=At(x+u,y+v,z);
                    dest[k+N*N]=At(x+u,y,z+v);
                    dest[k+2*N*N]=At(x,y+u,z+v);
                }
            }
            for(int j=0;j<3;j++)
            {
                int arm=(i+j+6)%3;
                watch.Restart();
                if(arm==2) volume.Read(x,y,z); else Direct(arm==1);
                if(i>=0) samples[arm][i]=watch.Elapsed.TotalMilliseconds;
            }
            if(!expected.AsSpan().SequenceEqual(mapped) ||
               !expected.AsSpan(0,N*N).SequenceEqual(volume.XY) ||
               !expected.AsSpan(N*N,N*N).SequenceEqual(volume.XZ) ||
               !expected.AsSpan(2*N*N).SequenceEqual(volume.YZ)) throw new Exception($"Mismatch {w} {x},{y},{z}");
        }
        Console.Write($"{w}x{h}x{d} open-full-ms={load:F3} managed-bytes(full/strip)={eager}/{allocated} median/p95-ms(full,map,strip)");
        foreach(var a in samples){Array.Sort(a);Console.Write($" {a[25]:F3}/{a[48]:F3}");}
        Console.WriteLine();
    }
}
