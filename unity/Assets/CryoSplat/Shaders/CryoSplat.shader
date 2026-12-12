Shader "CryoSplat/VolumetricGaussian"
{
    Properties
    {
        _OpacityGain ("Opacity Gain", Range(0.05, 4.0)) = 1.15
        _ScaleMultiplier ("Splat Scale Multiplier", Range(0.25, 3.0)) = 0.78
        _DensityMin ("Density Min", Range(0.0, 1.0)) = 0.26
        _DensityMax ("Density Max", Range(0.0, 1.0)) = 1.0
        _ColorMode ("Color Mode", Int) = 4
        _Gamma ("Density Gamma", Range(0.3, 3.0)) = 1.15
        _ShadingStrength ("3D Gradient Shading", Range(0.0, 1.0)) = 0.92
        _UseR2Radiative ("Use R2-Gaussian Radiative Physics", Float) = 1.0
        _RenderStyle ("Render Style (0=SculptedAO, 1=Glass, 2=LegacySoft)", Int) = 0
        _AoStrength ("Volumetric Ambient Occlusion", Range(0.0, 1.5)) = 1.05
        _DepthCue ("Depth Cue Fog", Range(0.0, 1.0)) = 0.48
        _CoherenceMin ("Noise Coherence Cutoff", Range(0.0, 0.9)) = 0.24
        _FocusDepth ("Camera Focus Depth", Float) = 28.0
        _VolumeRadius ("Volume Half-Diagonal", Float) = 18.0
        _BgColor ("Depth Cue Background Color", Color) = (0.018, 0.028, 0.052, 1.0)
    }

    SubShader
    {
        Tags
        {
            "RenderPipeline" = "UniversalPipeline"
            "Queue" = "Transparent"
            "RenderType" = "Transparent"
        }

        Pass
        {
            Name "CryoSplatPass"
            Tags { "LightMode" = "UniversalForward" }

            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            ZTest LEqual
            Cull Off

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_local _ CRYO_PERSPECTIVE

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct SplatGPU
            {
                float3 pos;
                float amp;
                float3 scale;
                float scalarDensity;
                float4 rot;
                float planarity;
                float linearity;
                float sphericity;
                float classId;
                float3 normal;
                float gradMag;
                float ao;
                float coherence;
                float curvature;
                float reserved;
            };

            struct SortPair
            {
                float depth;
                uint index;
            };

            StructuredBuffer<SplatGPU> _Splats;
            StructuredBuffer<SortPair> _SortBuffer;

            uint _SplatCount;
            float4x4 _SplatLocalToWorld;

            float _OpacityGain;
            float _ScaleMultiplier;
            float _DensityMin;
            float _DensityMax;
            float _Gamma;
            float _ShadingStrength;
            float _UseR2Radiative;
            int _ColorMode;
            int _RenderStyle;
            float _AoStrength;
            float _DepthCue;
            float _CoherenceMin;
            float _FocusDepth;
            float _VolumeRadius;
            float4 _BgColor;

            float3 _ClipMin;
            float3 _ClipMax;
            float3 _HighlightPos;
            float _HighlightRadius;

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
                half4  baseCol    : COLOR0;
                half3  normalWS   : TEXCOORD1;
                half3  tangentU   : TEXCOORD2;
                half3  tangentV   : TEXCOORD3;
                half3  viewDirWS  : TEXCOORD4;
                half4  sculptMeta : TEXCOORD5; // x=ao, y=gradMag, z=curvature, w=depthFogT
                #if defined(CRYO_PERSPECTIVE)
                float3 rayTerms   : TEXCOORD7;
                float2 shapeMeta  : TEXCOORD6; // keep the same cutoff as the vertex bounds
                #else
                half2  shapeMeta  : TEXCOORD6; // x=sigmaCut, y=planarity
                #endif
            };

            float3x3 QuatToMat(float4 q)
            {
                q = normalize(q);
                float x = q.x, y = q.y, z = q.z, w = q.w;
                float xx = x * x, yy = y * y, zz = z * z;
                float xy = x * y, xz = x * z, yz = y * z;
                float wx = w * x, wy = w * y, wz = w * z;
                return float3x3(
                    1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
                    2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
                    2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
                );
            }

            float3 ColorCryoIce(float t)
            {
                float3 c0 = float3(0.08, 0.22, 0.44);
                float3 c1 = float3(0.16, 0.64, 0.88);
                float3 c2 = float3(0.64, 0.93, 0.99);
                float3 c3 = float3(1.00, 0.99, 0.96);
                if (t < 0.35) return lerp(c0, c1, t / 0.35);
                if (t < 0.72) return lerp(c1, c2, (t - 0.35) / 0.37);
                return lerp(c2, c3, (t - 0.72) / 0.28);
            }

            float3 ColorMagma(float t)
            {
                float3 c0 = float3(0.16, 0.06, 0.32);
                float3 c1 = float3(0.62, 0.16, 0.50);
                float3 c2 = float3(0.96, 0.46, 0.20);
                float3 c3 = float3(0.99, 0.95, 0.72);
                if (t < 0.33) return lerp(c0, c1, t / 0.33);
                if (t < 0.66) return lerp(c1, c2, (t - 0.33) / 0.33);
                return lerp(c2, c3, (t - 0.66) / 0.34);
            }

            float3 ColorViridis(float t)
            {
                float3 c0 = float3(0.26, 0.08, 0.38);
                float3 c1 = float3(0.17, 0.48, 0.58);
                float3 c2 = float3(0.24, 0.76, 0.46);
                float3 c3 = float3(0.99, 0.91, 0.20);
                if (t < 0.33) return lerp(c0, c1, t / 0.33);
                if (t < 0.66) return lerp(c1, c2, (t - 0.33) / 0.33);
                return lerp(c2, c3, (t - 0.66) / 0.34);
            }

            float3 ColorSemanticClass(int cid, float t)
            {
                if (cid == 0) return lerp(float3(0.22, 0.34, 0.50), float3(0.64, 0.80, 0.94), t);
                if (cid == 7) return lerp(float3(0.10, 0.60, 0.82), float3(0.36, 0.96, 0.99), t); // MemBrain lipid membranes
                if (cid == 8) return lerp(float3(0.96, 0.42, 0.08), float3(1.00, 0.86, 0.30), t); // Unannotated Dark Matter
                if (cid == 1) return lerp(float3(0.88, 0.66, 0.16), float3(1.00, 0.88, 0.36), t); // ATP synthase / ferritin
                if (cid == 2) return lerp(float3(0.88, 0.24, 0.52), float3(1.00, 0.48, 0.72), t); // Cytosolic ribosome / beta-amylase
                if (cid == 3) return lerp(float3(0.90, 0.60, 0.14), float3(1.00, 0.82, 0.34), t); // Beta-galactosidase
                if (cid == 4) return lerp(float3(0.88, 0.24, 0.52), float3(1.00, 0.48, 0.72), t); // Cytosolic ribosome
                if (cid == 5) return lerp(float3(0.24, 0.76, 0.38), float3(0.46, 0.94, 0.58), t); // Thyroglobulin
                if (cid == 6) return lerp(float3(0.90, 0.24, 0.20), float3(1.00, 0.48, 0.38), t); // PP7 VLP capsid
                return float3(0.95, 0.85, 0.35);
            }

            // BEGIN projection helpers (also exercised by the Metal test)
            // Pick the longer equivalent eigenvector to avoid cancellation.
            float2 MajorAxis(float a, float b, float c)
            {
                float gap = 0.5f * (a - c);
                float span = sqrt(gap * gap + b * b);
                if (span == 0.0f) return float2(1.0f, 0.0f);
                return normalize(gap >= 0.0f ? float2(span + gap, b) : float2(b, span - gap));
            }

            // g is covariance between whitened screen displacement and relative
            // depth. The projected cutoff is an offset ellipse in this basis.
            float4 RayBounds(float2 g, float depthVar, float cutoff)
            {
                float k2 = cutoff * cutoff;
                float factor = k2 / max(0.1f, 1.0f - k2 * depthVar);
                float2 shift = factor * g;
                return float4(shift, sqrt(factor + shift * shift));
            }

            float2 RayUV(float2 uv, float3 terms)
            {
                float h = 1.0f + dot(uv, terms.xy);
                float divisor = h * h + terms.z * dot(uv, uv);
                return uv * rsqrt(max(1e-8f, divisor));
            }
            // END projection helpers

            Varyings Vert(uint vertexID : SV_VertexID)
            {
                Varyings o;
                o.positionCS = float4(0, 0, 0, 0);
                o.uv = float2(0, 0);
                #if defined(CRYO_PERSPECTIVE)
                o.rayTerms = float3(0, 0, 0);
                #endif
                o.baseCol = half4(0, 0, 0, 0);
                o.normalWS = half3(0, 1, 0);
                o.tangentU = half3(1, 0, 0);
                o.tangentV = half3(0, 1, 0);
                o.viewDirWS = half3(0, 0, 1);
                o.sculptMeta = half4(1, 0, 0, 0);
                o.shapeMeta = half2(1.75, 0);

                uint quadIdx = vertexID / 6;
                uint corner = vertexID % 6;
                uint splatIdx = _SortBuffer[quadIdx].index;

                if (splatIdx >= _SplatCount) return o;

                SplatGPU s = _Splats[splatIdx];

                if (any(s.pos < _ClipMin) || any(s.pos > _ClipMax)) return o;
                if (s.scalarDensity < _DensityMin || s.scalarDensity > _DensityMax) return o;

                int cid = (int)round(s.classId);

                // In Sculpted/Glass modes, cull isolated low-coherence vitreous-ice shot noise confetti
                if (_RenderStyle != 2 && _CoherenceMin > 0.01 && cid != 8)
                {
                    float reqCoh = (_ColorMode == 4 && cid == 0) ? max(_CoherenceMin, 0.50) : _CoherenceMin;
                    if (s.coherence < reqCoh && s.scalarDensity < 0.68) return o;
                }

                float3 worldPos = mul(_SplatLocalToWorld, float4(s.pos, 1.0)).xyz;
                float3 viewPos = TransformWorldToView(worldPos);
                float tz = -viewPos.z;
                if (tz < _ProjectionParams.y + 0.05) return o;

                // 3D Covariance Sigma_3D = R * S^2 * R^T
                float3x3 R = QuatToMat(s.rot);
                float3 sc = s.scale * _ScaleMultiplier;
                float3x3 M = float3x3(
                    R[0][0] * sc.x, R[0][1] * sc.y, R[0][2] * sc.z,
                    R[1][0] * sc.x, R[1][1] * sc.y, R[1][2] * sc.z,
                    R[2][0] * sc.x, R[2][1] * sc.y, R[2][2] * sc.z
                );
                float3x3 W = mul((float3x3)UNITY_MATRIX_V, (float3x3)_SplatLocalToWorld);
                float3x3 WR = mul(W, R);
                float3x3 WM = mul(W, M);
                float3x3 covCam = mul(WM, transpose(WM));

                // Exact R2-Gaussian analytical ray-thickness integration factor
                float3 rayCam = normalize(viewPos);
                float3 rayLocal = mul(transpose(WR), rayCam);
                float3 invS = rayLocal / max(sc, 1e-4);
                float sigmaRay = rsqrt(max(dot(invS, invS), 1e-6));
                float r2Factor = (_UseR2Radiative > 0.5) ? clamp(2.506628 * sigmaRay * 1.8, 0.22, 3.0) : 1.0;

                // EWA perspective Jacobian into screen pixel space
                float fx = 0.5 * abs(UNITY_MATRIX_P[0][0]) * _ScreenParams.x;
                float fy = 0.5 * abs(UNITY_MATRIX_P[1][1]) * _ScreenParams.y;
                float invTz = 1.0 / tz;
                float invTz2 = invTz * invTz;

                float3 j0 = float3(fx * invTz, 0.0, fx * viewPos.x * invTz2);
                float3 j1 = float3(0.0, fy * invTz, fy * viewPos.y * invTz2);

                float3 c0 = mul(covCam, j0);
                float3 c1 = mul(covCam, j1);

                float aaPad = (_RenderStyle == 0) ? 0.26 : 0.36;
                float a = dot(j0, c0) + aaPad;
                float b = dot(j0, c1);
                float c = dot(j1, c1) + aaPad;

                float mid = 0.5 * (a + c);
                float det = max(0.0, a * c - b * b);
                float disc = sqrt(max(0.0, mid * mid - det));
                float l1 = max(0.12, mid + disc);
                float l2 = max(0.12, mid - disc);

                float2 e1 = (abs(b) > 1e-5)
                    ? normalize(float2(l1 - c, b))
                    : ((a >= c) ? float2(1.0, 0.0) : float2(0.0, 1.0));
                float2 e2 = float2(-e1.y, e1.x);

                // Tight sigma cutoff in Sculpted mode eliminates overlapping fuzzy halos while fusing smoothly
                float sigmaCut = (_RenderStyle == 0) ? 1.92 : ((_RenderStyle == 1) ? 2.15 : 2.60);
                float r1 = min(sigmaCut * sqrt(l1), 115.0);
                float r2 = min(sigmaCut * sqrt(l2), 115.0);

                static const float2 kCorners[6] = {
                    float2(-1, -1), float2( 1, -1), float2( 1,  1),
                    float2(-1, -1), float2( 1,  1), float2(-1,  1)
                };
                float2 uvUnit = kCorners[corner];
                float2 pxOff = uvUnit.x * r1 * e1 + uvUnit.y * r2 * e2;

                o.uv = uvUnit * sigmaCut;
                #if defined(CRYO_PERSPECTIVE)
                float depthVar = covCam[2][2] * invTz2;
                // Fall back to bounded EWA if the cutoff approaches the eye plane.
                if (1.0 - sigmaCut * sigmaCut * depthVar >= 0.1)
                {
                    e1 = MajorAxis(a, b, c);
                    e2 = float2(-e1.y, e1.x);
                    float3 axis1 = mul(transpose(WM), e1.x * j0 + e1.y * j1);
                    float3 axis2 = mul(transpose(WM), e2.x * j0 + e2.y * j1);
                    float2 sigma = sqrt(float2(dot(axis1, axis1), dot(axis2, axis2)) + aaPad);
                    float2 g = float2(dot(axis1, WM[2]), dot(axis2, WM[2])) * invTz / sigma;
                    float4 bounds = RayBounds(g, depthVar, sigmaCut);
                    o.uv = bounds.xy + uvUnit * bounds.zw;
                    float2 px = o.uv * sigma;
                    pxOff = px.x * e1 + px.y * e2;
                    o.rayTerms = float3(g, max(0.0, depthVar - dot(g, g)));
                }
                #endif

                float4 centerCS = TransformWViewToHClip(viewPos);
                float sgnY = (UNITY_MATRIX_P[1][1] < 0.0) ? -1.0 : 1.0;

                o.positionCS = centerCS;
                o.positionCS.xy += float2(pxOff.x * 2.0 / _ScreenParams.x, pxOff.y * sgnY * 2.0 / _ScreenParams.y) * centerCS.w;

                // Base scientific transfer function albedo
                float tNorm = saturate((s.scalarDensity - _DensityMin) / max(0.001, _DensityMax - _DensityMin));
                float tCurve = pow(tNorm, _Gamma);

                float3 baseRgb;
                if (_ColorMode == 0)
                {
                    baseRgb = ColorCryoIce(tCurve);
                }
                else if (_ColorMode == 1)
                {
                    float3 morph = s.planarity * float3(0.14, 0.86, 0.98)
                                 + s.linearity * float3(1.00, 0.78, 0.24)
                                 + s.sphericity * float3(0.98, 0.34, 0.66);
                    baseRgb = lerp(morph * 0.65, morph * 1.15 + 0.06, tCurve);
                }
                else if (_ColorMode == 2)
                {
                    baseRgb = ColorMagma(tCurve);
                }
                else if (_ColorMode == 3)
                {
                    baseRgb = ColorViridis(tCurve);
                }
                else if (_ColorMode == 4)
                {
                    baseRgb = ColorSemanticClass(cid, tCurve);
                }
                else
                {
                    // Mode 5: Dark Matter Hunter
                    if (cid == 8) baseRgb = lerp(float3(1.00, 0.45, 0.08), float3(1.00, 0.92, 0.38), tCurve);
                    else if (cid == 0) baseRgb = lerp(float3(0.35, 0.38, 0.48), float3(1.00, 0.76, 0.34), tCurve);
                    else if (cid == 7) baseRgb = float3(0.10, 0.50, 0.68);
                    else baseRgb = float3(0.18, 0.26, 0.38);
                }

                // World-space surface normal & screen-aligned ellipse tangent basis for per-pixel dome shading
                float3 V = normalize(_WorldSpaceCameraPos - worldPos);
                float3 N = normalize(mul((float3x3)_SplatLocalToWorld, s.normal) + float3(0.0, 1e-4, 0.0));
                if (dot(N, V) < -0.10) N = -N;

                float3 camRightWS = UNITY_MATRIX_V[0].xyz;
                float3 camUpWS    = UNITY_MATRIX_V[1].xyz;
                float3 tU = normalize(e1.x * camRightWS + e1.y * camUpWS);
                float3 tV = normalize(e2.x * camRightWS + e2.y * camUpWS);

                // Optical density / alpha curve per render style
                float surfaceBoost = lerp(0.62, 1.38, s.gradMag);
                float cohFade = (_RenderStyle == 2) ? 1.0 : smoothstep(max(0.0, _CoherenceMin - 0.08), min(1.0, _CoherenceMin + 0.22), s.coherence);

                float alpha;
                if (_RenderStyle == 0)
                {
                    // Sculpted opaque-core surface ramp: strong solid surfaces, crisp cutoff on faint background haze
                    alpha = (0.28 + 1.55 * pow(tCurve, 0.72)) * s.amp * surfaceBoost * r2Factor * cohFade * _OpacityGain;
                }
                else if (_RenderStyle == 1)
                {
                    // Translucent glass volumetric: clean semi-transparent shells without foggy milkiness
                    alpha = (0.04 + 0.72 * tCurve) * s.amp * surfaceBoost * r2Factor * cohFade * _OpacityGain;
                }
                else
                {
                    // Legacy Soft Cloud (v0.6)
                    alpha = (0.05 + 0.62 * tCurve) * s.amp * surfaceBoost * r2Factor * _OpacityGain;
                }

                if (_ColorMode == 4 && cid == 0)
                {
                    alpha *= (_RenderStyle == 0) ? 0.045 : 0.14;
                }
                if (_ColorMode == 4 && (cid == 7 || cid == 8))
                {
                    alpha *= 1.45;
                }
                if (_ColorMode == 5)
                {
                    if (cid == 8) alpha = alpha * 2.2 + 0.28;
                    else if (cid == 0) alpha *= saturate(tCurve * 1.15);
                    else if (cid == 7) alpha *= 0.18;
                    else alpha *= 0.08;
                }

                if (_HighlightRadius > 0.01)
                {
                    float d = length(s.pos - _HighlightPos);
                    if (d < _HighlightRadius)
                    {
                        float h = 1.0 - (d / _HighlightRadius);
                        baseRgb = lerp(baseRgb, float3(1.0, 0.96, 0.42), 0.55 * h);
                        alpha += 0.35 * h;
                    }
                }

                // ChimeraX-style camera depth-cue factor (0 at foreground, 1 at far back of tomogram)
                float nearCue = max(0.5, _FocusDepth - _VolumeRadius * 0.55);
                float farCue  = _FocusDepth + _VolumeRadius * 1.15;
                float depthFogT = saturate((tz - nearCue) / max(1.0, farCue - nearCue));

                o.baseCol    = half4(baseRgb, min(alpha, 5.0));
                o.normalWS   = half3(N);
                o.tangentU   = half3(tU);
                o.tangentV   = half3(tV);
                o.viewDirWS  = half3(V);
                o.sculptMeta = half4(saturate(s.ao), saturate(s.gradMag), clamp(s.curvature, -1.0, 1.0), depthFogT);
                o.shapeMeta  = float2(sigmaCut, saturate(s.planarity));
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                float sigmaCut = max((float)i.shapeMeta.x, 0.5);
                float2 uv = i.uv;
                #if defined(CRYO_PERSPECTIVE)
                uv = RayUV(uv, i.rayTerms);
                #endif
                float r2 = dot(uv, uv);
                float rNorm2 = r2 / (sigmaCut * sigmaCut);
                if (rNorm2 >= 1.0) discard;

                float3 baseRgb = (float3)i.baseCol.rgb;
                float3 V = normalize((float3)i.viewDirWS);
                float3 N_grad = normalize((float3)i.normalWS);

                float aoRaw   = saturate((float)i.sculptMeta.x);
                float gradMag = saturate((float)i.sculptMeta.y);
                float curv    = (float)i.sculptMeta.z;
                float depthT  = saturate((float)i.sculptMeta.w);
                float plan    = (float)i.shapeMeta.y;

                // Per-pixel micro-dome normal blended with volumetric density-gradient normal
                float2 dUnit = uv / sigmaCut;
                float zDome = sqrt(max(0.06, 1.0 - saturate(dot(dUnit, dUnit))));
                float3 N_dome = normalize(dUnit.x * (float3)i.tangentU + dUnit.y * (float3)i.tangentV + zDome * V);

                // Follow smooth continuous 3D volumetric surface normals so adjacent splats fuse into silky ChimeraX surfaces!
                // (Only 6-14% micro-dome relief on low-gradient globular pockets — prevents pebbly/bubble-wrap seams!)
                float gradWeight = saturate(0.84 + 0.12 * gradMag + 0.10 * plan);
                float3 N = (_RenderStyle == 2) ? N_grad : normalize(lerp(N_dome, N_grad, gradWeight));

                float3 Lkey  = normalize(float3(0.52, 0.76, -0.39));
                float3 Lfill = normalize(float3(-0.64, -0.22, 0.73));
                float3 H     = normalize(Lkey + V);

                float3 rgb;
                half alpha;

                if (_RenderStyle == 0)
                {
                    // === MODE 0: SCULPTED CHIMERAX-STYLE AO SURFACE ===
                    float wrapKey = saturate((dot(N, Lkey) + 0.20) / 1.20);
                    float ndlFill = saturate(dot(N, Lfill) * 0.5 + 0.5);
                    float spec    = pow(saturate(dot(N, H)), 32.0) * (0.20 + 0.34 * gradMag);
                    float fresnel = pow(1.0 - saturate(dot(N, V)), 2.8);

                    // Deep 3D volumetric cavity darkening + subtle ridge/stalk highlight
                    float aoTerm   = saturate(lerp(1.0, 0.16 + 0.84 * pow(aoRaw, 1.35), _AoStrength));
                    float ridgeMod = 1.0 + 0.15 * curv * _AoStrength;
                    float3 albedo  = baseRgb * ridgeMod;

                    float3 diffLight = (0.18 + 1.12 * wrapKey) * float3(1.00, 0.99, 0.97)
                                     + (0.24 * ndlFill) * float3(0.48, 0.78, 1.00);
                    float3 litRgb = albedo * diffLight * aoTerm
                                  + float3(0.96, 0.98, 1.00) * (spec * (0.18 + 0.82 * aoTerm))
                                  + lerp(albedo, float3(0.72, 0.95, 1.00), 0.45) * (fresnel * 0.24 * aoTerm);

                    rgb = lerp(baseRgb * aoTerm, litRgb, _ShadingStrength);

                    // Seamless Gaussian-core fusion kernel: silky continuous sheets, zero oval bead seams, zero cloudiness
                    float core = exp(-1.75 * rNorm2);
                    float edge = smoothstep(1.0, 0.68, rNorm2);
                    float tau  = (float)i.baseCol.a * core * edge;
                    alpha = (half)(1.0 - exp(-tau * 2.40));
                    if (alpha < 0.012h) discard;
                }
                else if (_RenderStyle == 1)
                {
                    // === MODE 1: TRANSLUCENT GLASS WITH VOLUMETRIC AO ===
                    float wrapKey = saturate((dot(N, Lkey) + 0.22) / 1.22);
                    float ndlFill = saturate(dot(N, Lfill) * 0.5 + 0.5);
                    float spec    = pow(saturate(dot(N, H)), 28.0) * (0.30 + 0.30 * gradMag);
                    float fresnel = pow(1.0 - saturate(dot(N, V)), 2.2);
                    float aoTerm  = saturate(lerp(1.0, 0.16 + 0.84 * pow(aoRaw, 1.25), _AoStrength));

                    float3 litRgb = baseRgb * ((0.20 + 0.82 * wrapKey) + 0.18 * ndlFill * float3(0.50, 0.78, 1.0)) * aoTerm
                                  + float3(0.96, 0.98, 1.00) * (spec * aoTerm)
                                  + lerp(baseRgb, float3(0.75, 0.95, 1.00), 0.50) * (fresnel * 0.42 * aoTerm);

                    rgb = lerp(baseRgb * aoTerm, litRgb, _ShadingStrength);

                    float g = exp(-0.55 * r2) * smoothstep(1.0, 0.72, rNorm2);
                    float tau = (float)i.baseCol.a * g;
                    alpha = (_UseR2Radiative > 0.5) ? (half)(1.0 - exp(-tau * 1.45)) : (half)saturate(tau);
                    if (alpha < 0.008h) discard;
                }
                else
                {
                    // === MODE 2: LEGACY SOFT CLOUD (v0.6 A/B BASELINE) ===
                    float diffKey  = saturate(dot(N_grad, Lkey) * 0.65 + 0.35);
                    float diffFill = saturate(dot(N_grad, Lfill) * 0.5 + 0.5);
                    float spec     = pow(saturate(dot(N_grad, H)), 22.0) * 0.42 * gradMag;
                    float rim      = pow(1.0 - saturate(dot(N_grad, V)), 2.2) * 0.38 * gradMag;
                    float3 litRgb  = baseRgb * (0.34 + 0.78 * diffKey + 0.22 * diffFill * float3(0.55, 0.78, 1.0))
                                   + float3(0.95, 0.98, 1.0) * spec
                                   + lerp(baseRgb, float3(0.75, 0.94, 1.0), 0.5) * rim;
                    rgb = lerp(baseRgb, litRgb, _ShadingStrength * saturate(0.35 + 0.65 * gradMag));

                    float g = exp(-0.5 * r2);
                    float tau = (float)i.baseCol.a * g;
                    alpha = (_UseR2Radiative > 0.5) ? (half)(1.0 - exp(-tau * 1.35)) : (half)saturate(tau);
                    if (alpha < 0.005h) discard;
                }

                // ChimeraX-style depth cueing (foreground structures pop sharply, far background recedes cleanly)
                if (_RenderStyle != 2 && _DepthCue > 0.001)
                {
                    float fogT = saturate(depthT * _DepthCue);
                    rgb = lerp(rgb, _BgColor.rgb, fogT * 0.80);
                }

                return half4(rgb, alpha);
            }
            ENDHLSL
        }
    }
}
