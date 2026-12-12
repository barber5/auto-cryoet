// Check all nonnegative half values up to 5 and float peaks adjacent to rounding transitions.
import Foundation
import Metal
let device=MTLCreateSystemDefaultDevice()!
let source=try String(contentsOfFile:"unity/Assets/CryoSplat/Shaders/CryoSplat.shader", encoding:.utf8)
let helpers=source.components(separatedBy:"// BEGIN peak helper")[1]
    .components(separatedBy:"// END peak helper")[0].split(separator:"\n").dropFirst().joined(separator:"\n")
let code="""
#include <metal_stdlib>
using namespace metal;
\(helpers)
kernel void test(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    ushort bits=ushort(i%0x4500);
    float lo=float(as_type<half>(bits));
    float hi=float(as_type<half>(ushort(bits+1)));
    uint variant=(i/0x4500)%4;
    float peak=variant==0 ? lo : mix(lo,hi,variant==1 ? 0.4999f : (variant==2 ? 0.5f : 0.5001f));
    int style=int(i/(0x4500*4))%3;
    bool radiative=i>=(0x4500*4*3);
    float tau=float(half(peak));
    // Evaluate the original fragment at its maximum, the centre of the splat.
    half alpha;
    half threshold;
    if(style==0) {
        alpha=half(1.f-exp(-tau*2.4f)); threshold=0.012h;
    } else if(style==1) {
        alpha=radiative ? half(1.f-exp(-tau*1.45f)) : half(saturate(tau)); threshold=0.008h;
    } else {
        alpha=radiative ? half(1.f-exp(-tau*1.35f)) : half(saturate(tau)); threshold=0.005h;
    }
    bool skip=InvisiblePeak(peak,style,radiative ? 1.f : 0.f);
    out[i]=skip ? (alpha>=threshold ? 2u : 1u) : 0u;
}
"""
let lib=try device.makeLibrary(source:code,options:nil)
let kernel=try device.makeComputePipelineState(function:lib.makeFunction(name:"test")!)
let queue=device.makeCommandQueue()!
let cmd=queue.makeCommandBuffer()!
let enc=cmd.makeComputeCommandEncoder()!
let count=0x4500*4*3*2
let buf=device.makeBuffer(length:count*4,options:.storageModeShared)!
enc.setComputePipelineState(kernel)
enc.setBuffer(buf,offset:0,index:0)
enc.dispatchThreadgroups(MTLSize(width:count/256,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
enc.endEncoding()
cmd.commit()
cmd.waitUntilCompleted()
precondition(cmd.status == .completed)
let values=buf.contents().bindMemory(to:UInt32.self,capacity:count)
for mode in 0..<6 {
    let start=mode*count/6
    let group=UnsafeBufferPointer(start:values+start,count:count/6)
    let skipped=group.filter{$0==1}.count
    let failures=group.filter{$0==2}.count
    print("style",mode%3,"radiative",mode>=3,"tested",group.count,"skipped",skipped,"false skips",failures)
    precondition(failures==0 && skipped>0 && skipped<group.count)
}
