using System;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace CryoSplat
{
    // CSZ1: magic, little-endian record count, SHA256 of original bytes,
    // then blocks of mode (byte), payload length (uint32 LE), payload.
    internal static class SplatReader
    {
        const int Stride = 96, Block = 4096;

        static void Fill(Stream stream, byte[] data, int size)
        {
            for (int pos = 0; pos < size;)
            {
                int n = stream.Read(data, pos, size - pos);
                if (n == 0) throw new EndOfStreamException("Incomplete graphics data");
                pos += n;
            }
        }

        static void Restore(byte[] planes, byte[] output, int records, int mode)
        {
            for (int b = 0; b < 4; ++b)
                for (int f = 0; f < 24; ++f)
                {
                    int src = b * 24 * records + f * (mode == 2 ? 1 : records);
                    int step = mode == 2 ? 24 : 1;
                    int dst = f * 4 + b;
                    for (int r = 0; r < records; ++r, src += step, dst += Stride)
                        output[dst] = planes[src];
                }
            if (mode == 3)
            {
                for (int i = (records - 1) * Stride - 1; i >= 0; --i)
                    output[i] ^= output[i + Stride];
                return;
            }
            for (int i = 0; i < records * Stride; i += 4)
            {
                int sign = output[i] & 1;
                for (int b = i; b < i + 3; ++b)
                    output[b] = (byte)((output[b] >> 1) | ((output[b+1] & 1) << 7));
                output[i+3] = (byte)((output[i+3] >> 1) | (sign << 7));
            }
        }

        public static SplatGPU[] Load(string path, int expectedCount)
        {
            if (!BitConverter.IsLittleEndian || Marshal.SizeOf<SplatGPU>() != Stride)
                throw new NotSupportedException("Expected little-endian v0.7 graphics records");
            bool packed = path.EndsWith(".csz", StringComparison.OrdinalIgnoreCase);
            using (var reader = new BinaryReader(File.OpenRead(path)))
            using (var hash = packed ? SHA256.Create() : null)
            {
                var stream = reader.BaseStream;
                byte[] expectedHash = null;
                int count;
                if (packed)
                {
                    if (reader.ReadUInt32() != 0x315A5343) throw new InvalidDataException("Expected CSZ1");
                    count = reader.ReadInt32();
                    expectedHash = reader.ReadBytes(32);
                    if (expectedHash.Length != 32 || expectedCount <= 0)
                        throw new InvalidDataException("Missing digest or manifest count");
                }
                else
                {
                    if (stream.Length % Stride != 0) throw new InvalidDataException("Partial graphics record");
                    count = checked((int)(stream.Length / Stride));
                }
                if (count <= 0 || count > 16777216 || (expectedCount > 0 && count != expectedCount))
                    throw new InvalidDataException("Invalid splat count or mismatch with manifest");

                int capacity = Math.Min(count, Block) * Stride;
                var raw = new byte[capacity];
                var encoded = packed ? new byte[capacity] : null;
                var planes = packed ? new byte[capacity] : null;
                var result = new SplatGPU[count];
                var handle = GCHandle.Alloc(result, GCHandleType.Pinned);
                try
                {
                    for (int offset = 0; offset < count; offset += Block)
                    {
                        int records = Math.Min(Block, count - offset);
                        int bytes = records * Stride;
                        int mode = packed ? reader.ReadByte() : 0;
                        int size = packed ? reader.ReadInt32() : bytes;
                        if (mode > 3 || size <= 0 || size > bytes || (mode == 0 && size != bytes))
                            throw new InvalidDataException("Invalid graphics block");
                        if (mode == 0) Fill(stream, raw, bytes);
                        else
                        {
                            Fill(stream, encoded, size);
                            using (var block = new MemoryStream(encoded, 0, size, false))
                            using (var deflate = new DeflateStream(block, CompressionMode.Decompress))
                            {
                                Fill(deflate, planes, bytes);
                                if (deflate.ReadByte() != -1) throw new InvalidDataException("Oversized graphics block");
                            }
                            Restore(planes, raw, records, mode);
                        }
                        if (packed) hash.TransformBlock(raw, 0, bytes, raw, 0);
                        Marshal.Copy(raw, 0, IntPtr.Add(handle.AddrOfPinnedObject(), offset * Stride), bytes);
                    }
                    if (stream.Position != stream.Length) throw new InvalidDataException("Trailing graphics data");
                    if (packed)
                    {
                        hash.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
                        byte[] actual = hash.Hash;
                        for (int i = 0; i < actual.Length; ++i)
                            if (actual[i] != expectedHash[i]) throw new InvalidDataException("Graphics checksum mismatch");
                    }
                    return result;
                }
                finally { handle.Free(); }
            }
        }
    }
}
