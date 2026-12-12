// Perspective bounds for the optional close-up stress workload.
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
