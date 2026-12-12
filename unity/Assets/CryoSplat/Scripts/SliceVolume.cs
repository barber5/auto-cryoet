using System;
using System.IO;

namespace CryoSplat
{
    // File order is Z,Y,X with X contiguous. One read per intersecting Z plane
    // covers the YZ column, the XZ row and, at the centre, the entire XY crop.
    internal sealed class SliceVolume : IDisposable
    {
        public const int Size = 96;
        public readonly byte[] XY = new byte[Size * Size];
        public readonly byte[] XZ = new byte[Size * Size];
        public readonly byte[] YZ = new byte[Size * Size];
        private readonly int width, height, depth;
        private readonly FileStream file;
        private readonly byte[] strip;

        public SliceVolume(string path, int x, int y, int z)
        {
            if (x <= 0 || y <= 0 || z <= 0) throw new InvalidDataException("Invalid volume dimensions");
            width = x;
            height = y;
            depth = z;
            long expected = checked((long)x * y * z);
            file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.RandomAccess);
            try
            {
                if (file.Length != expected) throw new InvalidDataException("Unexpected volume length");
                strip = new byte[checked(width * Math.Min(height, Size))];
            }
            catch { file.Dispose(); throw; }
        }

        public void Dispose() => file.Dispose();

        public void Read(int cx, int cy, int cz)
        {
            if ((uint)cx >= width || (uint)cy >= height || (uint)cz >= depth)
                throw new ArgumentOutOfRangeException();
            Array.Clear(XY, 0, XY.Length);
            Array.Clear(XZ, 0, XZ.Length);
            Array.Clear(YZ, 0, YZ.Length);
            int x0 = cx - Size / 2, y0 = cy - Size / 2, z0 = cz - Size / 2;
            int left = Math.Max(0, x0), first = Math.Max(0, y0);
            int cols = Math.Min(width - left, Size - (left - x0));
            int rows = Math.Min(height - first, Size - (first - y0));
            int planes = Math.Min(depth - cz, Size / 2);
            int length = width * rows;
            for (int dz = -Math.Min(cz, Size / 2); dz < planes; ++dz)
            {
                int z = cz + dz;
                file.Position = ((long)z * height + first) * width;
                for (int done = 0; done < length;)
                {
                    int n = file.Read(strip, done, length - done);
                    if (n == 0) throw new EndOfStreamException();
                    done += n;
                }
                int output = (z - z0) * Size;
                Buffer.BlockCopy(strip, (cy - first) * width + left, XZ, output + (left - x0), cols);
                for (int row = 0; row < rows; ++row)
                {
                    int v = first - y0 + row;
                    YZ[output + v] = strip[row * width + cx];
                    if (dz == 0) Buffer.BlockCopy(strip, row * width + left, XY, v * Size + (left - x0), cols);
                }
            }
        }
    }
}
