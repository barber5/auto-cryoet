"""Standalone HLSL check. Unity import, platform translation and bindings remain separate."""
from pathlib import Path
import subprocess, tempfile

shaders=Path(__file__).resolve().parents[2]/'unity/Assets/CryoSplat/Shaders'
core="""
float4x4 UNITY_MATRIX_V, UNITY_MATRIX_P;
float4 _ProjectionParams, _ScreenParams;
float3 _WorldSpaceCameraPos;
float3 TransformWorldToView(float3 p) {return mul(UNITY_MATRIX_V,float4(p,1)).xyz;}
float4 TransformWViewToHClip(float3 p) {return mul(UNITY_MATRIX_P,float4(p,1));}
"""
src=(shaders/'CryoSplat.shader').read_text().split('HLSLPROGRAM')[1].split('ENDHLSL')[0]
src=src.replace('#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"',core)
with tempfile.TemporaryDirectory() as tmp:
    def compile_stage(body,entry,stage):
        cmd=['glslang','-D','-V','--stdin','-S',stage,'-e',entry,'--auto-map-bindings','--auto-map-locations']
        subprocess.run(cmd,input=body,cwd=tmp,text=True,check=True)
    for define in ('','#define CRYO_PERSPECTIVE 1\n'):
        compile_stage(define+src,'Vert','vert')
        compile_stage(define+src,'Frag','frag')
    compute=(shaders/'SplatSort.compute').read_text()
    for name in ('CSComputeDepths','CSBitonicSort'):
        compile_stage(compute,name,'comp')
print('PASS: both vertex and fragment variants and two original compute entries')
