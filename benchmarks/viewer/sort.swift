// Run from the repository root. Use the Unity kernels with Metal entry signatures.
import Foundation
import Metal

let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let source = try String(contentsOfFile:"unity/Assets/CryoSplat/Shaders/SplatSort.compute", encoding:.utf8)
precondition(source.contains("#define TILE 512") && source.contains("[numthreads(256, 1, 1)]\nvoid CSLocalSort"))
func body(_ entry:String) -> String {
    let s = source.components(separatedBy:"void " + entry + "(")[1]
    return String(s[s.firstIndex(of:"{")!...].components(separatedBy:"\n}")[0]) + "\n}"
}
let code = """
#include <metal_stdlib>
using namespace metal;
struct SortPair { float depth; uint index; };
#define _SortCount args.x
#define _BitonicK args.y
#define _BitonicJ args.z
kernel void globalSort(device SortPair* _SortBuffer [[buffer(0)]], constant uint4& args [[buffer(1)]],
                       uint3 id [[thread_position_in_grid]])
\(body("CSBitonicSort"))
#define GroupMemoryBarrierWithGroupSync() threadgroup_barrier(mem_flags::mem_threadgroup)
kernel void localSort(device SortPair* _SortBuffer [[buffer(0)]], constant uint4& args [[buffer(1)]],
                      uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
\(body("CSLocalSort").replacingOccurrences(of:"{\n    uint baseIndex",with:"{\n    threadgroup SortPair tilePairs[TILE];\n    uint baseIndex"))
"""
struct Pair: Equatable { let depth:Float; let index:UInt32 }
struct Pass { let k:Int; let j:Int }
func plan(_ n:Int,_ tile:Int) -> [Pass] {
    var passes = [Pass]()
    if tile > 1 { passes.append(Pass(k:0,j:0)) }
    var k = tile*2
    while k <= n {
        var j = k/2
        while j >= tile { passes.append(Pass(k:k,j:j)); j /= 2 }
        if tile > 1 { passes.append(Pass(k:k,j:0)) }
        k *= 2
    }
    return passes
}
let tiles = [1,128,256,512,1024]
var pipelines = [Int: MTLComputePipelineState]()
for t in tiles {
    let lib = try gpu.makeLibrary(source:"#define TILE \(max(t,128))\n"+code,options:nil)
    pipelines[t] = try gpu.makeComputePipelineState(function:lib.makeFunction(name:t==1 ? "globalSort":"localSort")!)
}
func run(_ input:[Pair],_ t:Int) -> ([Pair],Double) {
    let n = input.count
    let buf = gpu.makeBuffer(bytes:input,length:n*8,options:.storageModeShared)!
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setBuffer(buf,offset:0,index:0)
    for p in plan(n,t) {
        let threads = p.j==0 ? t/2 : 256
        var args = SIMD4<UInt32>(UInt32(n),UInt32(p.k),UInt32(p.j),0)
        enc.setComputePipelineState(pipelines[p.j==0 ? t:1]!)
        enc.setBytes(&args,length:16,index:1)
        enc.dispatchThreadgroups(MTLSize(width:p.j==0 ? n/t : (n+255)/256,height:1,depth:1),
                                 threadsPerThreadgroup:MTLSize(width:threads,height:1,depth:1))
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed,"\(String(describing:cmd.error))")
    let pairs = buf.contents().bindMemory(to:Pair.self,capacity:n)
    return (Array(UnsafeBufferPointer(start:pairs,count:n)), (cmd.gpuEndTime-cmd.gpuStartTime)*1000)
}
print(gpu.name,"GPU milliseconds, median of 11 after warmup. CPU is wall ms for Swift sorted.")
var seed:UInt32 = 9817
func benchmark(_ name:String, _ depths:[Float]) {
    let count = depths.count
    var n = 1
    while n < count { n *= 2 }
    let ts = tiles.filter{$0 <= n}
    let input:[Pair] = (0..<n).map { i in
        return Pair(depth:i<count ? depths[i] : -1e9,index:UInt32(i))
    }
    let ref = run(input,1).0
    let start = ProcessInfo.processInfo.systemUptime
    let sorted = input.sorted{$0.depth > $1.depth}
    let cpu = (ProcessInfo.processInfo.systemUptime-start)*1000
    precondition(ref.map{$0.depth} == sorted.map{$0.depth})
    precondition(Set(ref.map{$0.index}).count == n && ref.allSatisfy{input[Int($0.index)] == $0})
    var times = [Int:[Double]]()
    for round in 0...11 {
        for i in ts.indices {
            let t = ts[(i+round)%ts.count]
            let (out,ms) = run(input,t)
            precondition(out == ref,"order changed at \(count), tile \(t)")
            if round>0 {times[t,default:[]].append(ms)}
        }
    }
    print(name,count,String(format:"cpu %.4f",cpu),ts.map{t in "\(t)/\(plan(n,t).count):"+String(format:"%.4f",times[t]!.sorted()[5])}.joined(separator:" "))
}

for count in [128,511,512,513,55610,64150,64616,65536,65537] {
    benchmark("generated", (0..<count).map { _ in
        seed = seed &* 1664525 &+ 1013904223
        return count%2==0 ? Float(seed%31) : Float(seed)/Float(UInt32.max)
    })
}
benchmark("equal",Array(repeating:Float(-1),count:1025))
benchmark("reverse",(0..<4095).map{Float($0-2048)})

// Exercise actual point positions in the repository without requiring a volume export.
struct Point: Decodable {
    struct Location: Decodable { let x,y,z:Float }
    let location:Location
}
let root = URL(fileURLWithPath:"data/czi_10301/annotations")
var points = [Point.Location]()
for url in try FileManager.default.contentsOfDirectory(at:root,includingPropertiesForKeys:nil)
    .filter({$0.pathExtension=="ndjson"}).sorted(by:{$0.path<$1.path}) {
    for row in try String(contentsOf:url,encoding:.utf8).split(separator:"\n") {
        points.append(try JSONDecoder().decode(Point.self,from:Data(row.utf8)).location)
    }
}
precondition(!points.isEmpty)
benchmark("points-axis",points.map{$0.z})
benchmark("points-oblique",points.map{0.6*$0.x - 0.8*$0.y})
