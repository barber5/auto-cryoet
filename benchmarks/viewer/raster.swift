// Run at repository root after raster.py. Measures draw commands, excluding uploads.
import Foundation
import Metal
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let shader = try String(contentsOfFile:"unity/Assets/CryoSplat/Shaders/CryoSplat.shader",encoding:.utf8)
let helpers = shader.components(separatedBy:"// BEGIN peak helper")[1]
    .components(separatedBy:"// END peak helper")[0].split(separator:"\n").dropFirst().joined(separator:"\n")
let boundsCode = try String(contentsOfFile:"benchmarks/viewer/raster_bounds.hlsl",encoding:.utf8)
let src = """
#include <metal_stdlib>
using namespace metal;
\(helpers)
\(boundsCode)
struct Out { float4 pos [[position]]; float2 uv; float3 terms; float peak; float shade; };
struct Record { float4 centreVar; float4 axes; float4 depthPeak; };
constant float2 quadCorners[]={{-1,-1},{1,-1},{1,1},{-1,-1},{1,1},{-1,1}};
constant float a=0.41421357f;
constant float2 oct[]={{-a,-1},{a,-1},{1,-a},{1,a},{a,1},{-a,1},{-1,a},{-1,-a}};
vertex Out vert(uint id [[vertex_id]],device const Record *in [[buffer(0)]],
                constant float &gain [[buffer(1)]]) {
    uint count=MODE==3 ? 18 : 6;
    uint index=id/count, j=id%count;
    Record p=in[index];
    float peak=float(half(p.depthPeak.w*gain));
    Out o={float4(2,2,0,1),float2(0),float3(0),peak,float(index%127)/126.f};
    if(MODE>0 && InvisiblePeak(p.depthPeak.w*gain,0,1.f)) return o;
    float k=1.92f;
    float2 corner=quadCorners[j%6];
    if(MODE==3) corner=oct[j%3==0 ? 0 : (j/3+j%3)];
    float2 sigma=sqrt(p.centreVar.zw+0.26f);
    float2 g=p.depthPeak.xy/sigma;
    float c=p.depthPeak.z;
    float2 px;
    if(1-k*k*c >= 0.1f) {
        float limit=k;
        if(MODE==2) {
            float ratio=max(1.f,peak*(2.4f/0.0118f));
            float q=min(1.f,log(ratio)/1.75f);
            q=min(q,max(.68f,1.f-.32f*rsqrt(3.f*ratio*exp(-1.75f*.68f))));
            limit=min(k,k*sqrt(q)+0.002f);
        }
        float4 bounds=RayBounds(g,c,limit);
        o.uv=bounds.xy+corner*bounds.zw;
        if(MODE==3) {
            float off=bounds.x*bounds.y/bounds.z;
            o.uv.y=bounds.y+off*corner.x+sqrt(max(0.f,bounds.w*bounds.w-off*off))*corner.y;
        }
        px=o.uv*sigma;
        o.terms=float3(g,max(0.f,c-dot(g,g)));
    } else {
        px=corner*min(k*sigma,115.f);
        o.uv=corner*k;
    }
    float2 screen=p.centreVar.xy+px.x*p.axes.xy+px.y*p.axes.zw;
    o.pos=float4(screen/float2(640,360),0,1);
    return o;
}
fragment half4 frag(Out i [[stage_in]]) {
    float2 uv=RayUV(i.uv,i.terms);
    float q=dot(uv,uv)/(1.92f*1.92f);
    if(q>=1.f) discard_fragment();
    float w=exp(-1.75f*q)*(1.f-smoothstep(.68f,1.f,q));
    half alpha=half(1.f-exp(-i.peak*w*2.40f));
    if(alpha<0.012h) discard_fragment();
    return half4(half(i.shade),half(1-i.shade),half(0.4f),alpha);
}
"""
let width=1280,height=720
let texDesc=MTLTextureDescriptor.texture2DDescriptor(pixelFormat:.rgba8Unorm,width:width,height:height,mipmapped:false)
texDesc.storageMode = .shared
texDesc.usage = .renderTarget
let tex=gpu.makeTexture(descriptor:texDesc)!
let pass=MTLRenderPassDescriptor()
pass.colorAttachments[0].texture=tex
pass.colorAttachments[0].loadAction = .clear
pass.colorAttachments[0].storeAction = .store
let modes=Array(0...3)
let pipelines=try modes.map { m -> MTLRenderPipelineState in
    let lib=try gpu.makeLibrary(source:"#define MODE \(m)\n"+src,options:nil)
    let d=MTLRenderPipelineDescriptor()
    d.vertexFunction=lib.makeFunction(name:"vert")
    d.fragmentFunction=lib.makeFunction(name:"frag")
    let color=d.colorAttachments[0]!
    color.pixelFormat = .rgba8Unorm
    color.isBlendingEnabled=true
    color.sourceRGBBlendFactor = .sourceAlpha
    color.sourceAlphaBlendFactor = .sourceAlpha
    color.destinationRGBBlendFactor = .oneMinusSourceAlpha
    color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
    return try gpu.makeRenderPipelineState(descriptor:d)
}
func draw(_ buf:MTLBuffer,_ mode:Int,_ scale:Float)->Double {
    var gain=scale
    let cb=queue.makeCommandBuffer()!
    let enc=cb.makeRenderCommandEncoder(descriptor:pass)!
    enc.setRenderPipelineState(pipelines[mode])
    enc.setVertexBuffer(buf,offset:0,index:0)
    enc.setVertexBytes(&gain,length:4,index:1)
    enc.drawPrimitives(type:.triangle,vertexStart:0,vertexCount:buf.length/48*(mode==3 ? 18 : 6))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed)
    return 1000*(cb.gpuEndTime-cb.gpuStartTime)
}
func pixels()->[UInt8] {
    var bytes=[UInt8](repeating:0,count:width*height*4)
    tex.getBytes(&bytes,bytesPerRow:width*4,from:MTLRegionMake2D(0,0,width,height),mipmapLevel:0)
    return bytes
}
let dir=URL(fileURLWithPath:CommandLine.arguments[1])
print(gpu.name,"1280x720, median ms / differing bytes / max delta, quad cull tight octagon")
for file in try FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:nil).sorted(by:{$0.path<$1.path}) where file.pathExtension=="raster" {
    let data=try Data(contentsOf:file)
    precondition(data.count>0 && data.count%48==0)
    let buf=data.withUnsafeBytes{gpu.makeBuffer(bytes:$0.baseAddress!,length:data.count,options:.storageModeShared)!}
    for scale:Float in [1,0.045] {
        var ref=[UInt8]()
        var details=[String]()
        for m in modes {
            _=draw(buf,m,scale)
            let out=pixels()
            if m==0 {ref=out;precondition(out.contains{$0>0})}
            var count=0, peak=0
            for j in ref.indices where ref[j] != out[j] {
                count+=1
                peak=max(peak,abs(Int(out[j])-Int(ref[j])))
            }
            if m==1 {precondition(count==0,"Rejected visible contributions")}
            details.append("/\(count)/\(peak)")
        }
        var times=modes.map{_ in [Double]()}
        for r in 0..<13 {
            for i in modes {
                let m=(r+i)%modes.count
                times[m].append(draw(buf,m,scale))
            }
        }
        print(file.deletingPathExtension().lastPathComponent,buf.length/48,scale,
              modes.map{String(format:"%.3f",times[$0].sorted()[6])+details[$0]}.joined(separator:" "))
    }
}
