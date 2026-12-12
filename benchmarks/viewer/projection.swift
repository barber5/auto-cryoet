// swiftc -O projection.swift -o ... and pass the --metal-input path.
import Foundation
import Metal
let device = MTLCreateSystemDefaultDevice()!
let shader = try String(contentsOfFile:"unity/Assets/CryoSplat/Shaders/CryoSplat.shader", encoding:.utf8)
let helpers = shader.components(separatedBy:"// BEGIN projection helpers")[1]
    .components(separatedBy:"// END projection helpers")[0].split(separator:"\n").dropFirst().joined(separator:"\n")
let src = """
#include <metal_stdlib>
using namespace metal;
\(helpers)
kernel void project(device const float *cases [[buffer(0)]], device float *result [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    device const float *p = cases + (i / 256) * 519;
    float a=p[0], b=p[1], c=p[2];
    float2 v=float2(p[3],p[4]);
    float depthVar=p[5], k=p[6];
    float2 e=MajorAxis(a,b,c), h=float2(-e.y,e.x);
    float2 diag=float2(a,c);
    float2 sigma=sqrt(float2(dot(e*e,diag),dot(h*h,diag))+2.f*b*float2(e.x*e.y,h.x*h.y));
    float2 g=float2(dot(e,v),dot(h,v))/sigma;
    float4 bounds=RayBounds(g,depthVar,k);
    uint j=7+2*(i%256);
    float2 pixel=float2(p[j],p[j+1]);
    float2 uv=float2(dot(pixel,e),dot(pixel,h))/sigma;
    float2 corrected=RayUV(uv,float3(g,max(0.f,depthVar-dot(g,g))));
    float d=dot(corrected,corrected);
    result[i]=!isfinite(d) ? -1.f : (all(abs(uv-bounds.xy)<=bounds.zw) && d<k*k ? exp(-0.5f*d) : 0.f);
}
"""
let lib = try device.makeLibrary(source:src,options:nil)
let pipeline = try device.makeComputePipelineState(function:lib.makeFunction(name:"project")!)
let path = CommandLine.arguments[1]
let input = try Data(contentsOf:URL(fileURLWithPath:path))
let ref = try Data(contentsOf:URL(fileURLWithPath:path+".ref"))
let n = ref.count/4
precondition(n>0 && n%256==0 && input.count==n/256*519*4)
let a = input.withUnsafeBytes {device.makeBuffer(bytes:$0.baseAddress!,length:input.count,options:.storageModeShared)!}
let b = device.makeBuffer(length:ref.count,options:.storageModeShared)!
let queue=device.makeCommandQueue()!
let cb=queue.makeCommandBuffer()!
let enc=cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pipeline)
enc.setBuffer(a,offset:0,index:0)
enc.setBuffer(b,offset:0,index:1)
enc.dispatchThreadgroups(MTLSize(width:n/256,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
enc.endEncoding()
cb.commit()
cb.waitUntilCompleted()
precondition(cb.status == .completed)
let out=b.contents().bindMemory(to:Float.self,capacity:n)
var total=0.0, peak=0.0, misses=0, extras=0
ref.withUnsafeBytes { raw in
    let r=raw.bindMemory(to:Float.self)
    for i in 0..<n {
        precondition(out[i].isFinite && out[i]>=0)
        let diff=Double(abs(out[i]-r[i]))
        total+=diff
        peak=max(peak,diff)
        if r[i]>0 && out[i]==0 { misses+=1 }
        if r[i]==0 && out[i]>0 { extras+=1 }
    }
}
print(device.name,n,"rays, mean absolute error",total/Double(n),"max",peak,"misses",misses,"extras",extras)
if total/Double(n)>1e-5 || misses+extras>n/10000 {exit(1)}
