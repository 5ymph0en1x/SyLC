// synth3d_layers.hlsl -- contour layers: a depth STEP rendered as a soft near
// layer over a continued far layer (plan 2026-12-06, "decoupe des contours").
//
// Real-time port of tools_dev/prototype_contour_layers.py (v4), which the
// viewer preferred in a blind A/B in relief on sharp subjects and found level
// on landscapes. The legacy warp (synth3d.hlsl) is untouched; this file is a
// separate path, with its own entry points and resources, that the host
// selects (Synth3D::set_contour_layers; the player turns it on).
//
// Why. The legacy warp cuts the picture where the depth map says a contour
// is. At 4K one texel of the depth grid covers 5 pixels, so the cut lands a
// few pixels off the picture's edge and paints a sliver of the wrong layer.
// Here a step is not cut: the near side is a layer with an ALPHA taken from
// the picture's colours, the far side is continued under it, each layer is
// moved with its own smooth disparity and the two are composited.
//
// Only a step is split. A slope or the wide soft halo the depth map puts
// around a small object is one surface: it keeps one layer and the plain
// smooth warp (splitting those cut a flying craft in pieces and striped the
// inside of a rock in the prototype's v3).
//
// Analysis runs at LOW resolution (about 960 wide), in eleven small passes:
//   Base   picture and depth at low resolution
//   Guide  guided-filter coefficients (depth as a local linear function of
//          luma), then Align: their mean, and the aligned depth
//   SpanH/SpanV   height of the depth transition in a small and in a triple
//          window -> where the steps are (tall AND sharp), their mid level
//   NearH/NearV   every texel's nearest step (exact, separable)
//   ExtH/ExtV     each layer's depth continued across the step
//   RefH/RefV     the colour of each side, for the matte and for the fill
// The two final passes (luma, chroma) evaluate, per eye, one inverse warp
// per layer at full resolution; the aligned depth and the alpha use the
// full-resolution picture there.
#include "synth3d.hlsl"

Texture2D<float4> LayA : register(t12);
Texture2D<float4> LayB : register(t13);
Texture2D<float4> LayC : register(t14);
Texture2D<float4> LayD : register(t15);
Texture2D<float4> LayE : register(t16);

cbuffer LayersCB : register(b1) {
    float2 low_size;     // c0.xy low-resolution width, height
    float2 low_texel;    // c0.zw their inverses
    int guide_r;         // c1.x  guided-filter box radius (low texels)
    int step_r1;         // c1.y  small window of the step test
    int step_r3;         // c1.z  triple window
    int zone_r;          // c1.w  search radius of the nearest step
    int ref_r;           // c2.x  radius of the side-colour estimate
    float zone_radius;   // c2.y  reach of a step, low texels (<= zone_r)
    float min_height;    // c2.z  a step is at least this tall (nearness)
    float min_sharp;     // c2.w  ... and holds this share of its height in
                         //       the small window
    float guide_eps;     // c3.x  guided-filter regularization
    float far_free;      // c3.y  1 = the two layers share a soft edge's mix
                         //       (split_layers); 0 = first port's layers
    float transport_steps;
    float volume_gain;
    float floating_window;
    float fast_layers;
    float2 layers_reserved;
};


int2 low_clamp(int2 p) {
    return clamp(p, int2(0, 0), int2(low_size) - 1);
}

// ---- Base: picture and depth at low resolution ----------------------------
// xyzw = luma, nearness, U, V (picture normalized by plane_scale). Rows of an
// encoded matte repeat the first content row, so that the letterbox is not a
// depth step.
float4 PS_LayersBase(VSOut i) : SV_Target {
    float v_lo = crop_top + 0.5 * inv_h;
    float v_hi = 1.0 - crop_bottom - 0.5 * inv_h;
    float2 q = 0.25 * low_texel;
    float3 yuv = 0.0;
    [unroll] for (int k = 0; k < 4; ++k) {
        float2 t = i.uv + float2((k & 1) ? q.x : -q.x, (k & 2) ? q.y : -q.y);
        t.y = clamp(t.y, v_lo, v_hi);
        yuv += float3(SrcY.SampleLevel(linSmp, t, 0),
                      SrcU.SampleLevel(linSmp, t, 0),
                      SrcV.SampleLevel(linSmp, t, 0));
    }
    yuv = saturate(yuv * (0.25 * plane_scale));
    float2 c = float2(i.uv.x, clamp(i.uv.y, v_lo, v_hi));
    float2 g = saturate(source_to_depth_uv(c));
    float2 geo = Geometry.SampleLevel(linSmp, g, 0);
    [branch] if (transport_steps > 0.0) {
        float3 motion = Transport.SampleLevel(linSmp, g, 0).xyz;
        float2 delta = (motion.xy - 0.5) * 128.0 * depth_texel * transport_steps;
        float2 old = g - delta;
        float3 check = Transport.SampleLevel(linSmp, saturate(old), 0).xyz;
        float2 prior = Geometry.SampleLevel(linSmp, saturate(old), 0);
        // Reject inconsistent vectors, occlusions and off-image transport.
        float trust = smoothstep(0.65, 0.95, min(motion.z, check.z)) *
                      smoothstep(0.45, 0.85, min(geo.y, prior.y)) *
                      (1.0 - smoothstep(1.0, 3.0, 128.0 * length(motion.xy - check.xy)));
        if (all(old == saturate(old)) && length(delta) < 0.08)
            geo.x = lerp(geo.x, prior.x, trust);
    }
    float n = effective_nearness(geo);
    // Boost low-contrast curvature only. Do not amplify a silhouette or
    // alter the sign of a disparity at the convergence plane.
    [branch] if (volume_gain > 0.0) {
        float base = GeometryLow.SampleLevel(linSmp, g, 0);
        float residual = n - base;
        float gate = smoothstep(0.70, 0.95, geo.y) *
                     (1.0 - smoothstep(0.035, 0.085, abs(residual)));
        float limit = min(0.008, 0.25 * abs(n - convergence));
        n = saturate(n + clamp(residual * volume_gain * gate, -limit, limit));
    }
    return float4(yuv.x, n, yuv.y, yuv.z);
}

// ---- Guide / Align: the depth edge moved onto the picture's edge ----------
// He et al.'s guided filter with the coefficients computed at low
// resolution: nearness ~ a * luma + b inside a window. LayA = Base.
float4 PS_LayersGuide(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float sI = 0.0, sP = 0.0, sIP = 0.0, sII = 0.0, count = 0.0;
    [loop] for (int dy = -guide_r; dy <= guide_r; ++dy) {
        [loop] for (int dx = -guide_r; dx <= guide_r; ++dx) {
            float4 t = LayA.Load(int3(low_clamp(p + int2(dx, dy)), 0));
            sI += t.x; sP += t.y; sIP += t.x * t.y; sII += t.x * t.x;
            count += 1.0;
        }
    }
    float mI = sI / count, mP = sP / count;
    float a = (sIP / count - mI * mP) / (sII / count - mI * mI + guide_eps);
    return float4(a, mP - a * mI, 0.0, 0.0);
}

// LayA = Guide, LayB = Base. xyzw = mean a, mean b, aligned depth, luma.
float4 PS_LayersAlign(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float2 sum = 0.0;
    float count = 0.0;
    [loop] for (int dy = -guide_r; dy <= guide_r; ++dy) {
        [loop] for (int dx = -guide_r; dx <= guide_r; ++dx) {
            sum += LayA.Load(int3(low_clamp(p + int2(dx, dy)), 0)).xy;
            count += 1.0;
        }
    }
    sum /= count;
    float luma = LayB.Load(int3(p, 0)).x;
    return float4(sum, saturate(sum.x * luma + sum.y), luma);
}

// ---- SpanH / SpanV: where the depth has a step ----------------------------
// LayA = Align. xyzw = max, min in the small window; max, min in the triple.
float4 PS_LayersSpanH(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float hi1 = 0.0, lo1 = 1.0, hi3 = 0.0, lo3 = 1.0;
    [loop] for (int dx = -step_r3; dx <= step_r3; ++dx) {
        float v = LayA.Load(int3(low_clamp(p + int2(dx, 0)), 0)).z;
        hi3 = max(hi3, v); lo3 = min(lo3, v);
        if (abs(dx) <= step_r1) { hi1 = max(hi1, v); lo1 = min(lo1, v); }
    }
    return float4(hi1, lo1, hi3, lo3);
}

// A step holds (nearly) all of its height inside the small window; a ramp
// gains height in proportion to the window. LayA = SpanH, LayB = Align.
// xyzw = mid level, height, strength (0 = not a step), aligned depth.
// The strength rises from 0 at the two thresholds, so that a step which
// appears or fades from one frame to the next does so without a jump.
float4 PS_LayersSpanV(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float hi1 = 0.0, lo1 = 1.0, hi3 = 0.0, lo3 = 1.0;
    [loop] for (int dy = -step_r3; dy <= step_r3; ++dy) {
        float4 v = LayA.Load(int3(low_clamp(p + int2(0, dy)), 0));
        hi3 = max(hi3, v.z); lo3 = min(lo3, v.w);
        if (abs(dy) <= step_r1) { hi1 = max(hi1, v.x); lo1 = min(lo1, v.y); }
    }
    float height = hi1 - lo1;
    float sharp = height / max(hi3 - lo3, 1e-3);
    float strength = min(saturate((height - min_height) / 0.03),
                         saturate((sharp - min_sharp) / 0.15));
    return float4(0.5 * (hi1 + lo1), height, strength,
                  LayB.Load(int3(p, 0)).z);
}

// ---- NearH / NearV: every texel's nearest step (separable, exact) ---------
// LayA = SpanV. xyzw = |dx| to the nearest step of the row (1e4 = none),
// then its level, height and the confidence in extending its layers.
float4 PS_LayersNearH(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    // The inverse warp iterates x = destination - shift(x). If the
    // horizontal shift changes by a texel per texel, that iteration can
    // alternate between the two sides. A weak shoulder then stamps a
    // second contour on the revealed background. Estimate this risk on
    // the aligned grid for both eyes before any local safety correction.
    // The gradient uses adjacent samples already fetched by this pass.
    float support = 0.0;
    float shift_scale = 0.5 * abs(max_disp) * low_size.x;
    float prev_shift = 0.0;
    float prev_strength = 0.0;
    float4 best = float4(1e4, 0.0, 1.0, 0.0);
    [loop] for (int dx = -zone_r; dx <= zone_r; ++dx) {
        float4 t = LayA.Load(int3(low_clamp(p + int2(dx, 0)), 0));
        float d = abs((float)dx);
        if (t.z > 0.0 && d < best.x) best = float4(d, t.x, t.y, t.z);
        float shift = shift_scale * comfortable_depth_offset(t.w);
        if (dx > -zone_r) {
            float gradient = abs(shift - prev_shift);
            float edge_support = smoothstep(0.55, 1.0, gradient) * max(prev_strength, t.z);
            float midpoint = abs((float)dx - 0.5);
            float falloff = smoothstep(0.40 * zone_radius, 0.80 * zone_radius, midpoint);
            support = max(support, edge_support * (1.0 - falloff));
        }
        prev_shift = shift;
        prev_strength = t.z;
    }
    // Retain the nearest step's position, level and height. Extend its
    // layer separation only, never the source colours or the matte.
    best.w = max(best.w, support);
    return best;
}

// LayA = NearH, LayB = SpanV. The step map: xyzw = level, height, distance
// (low texels; 2 * zone_radius when no step is in reach), strength.
float4 PS_LayersNearV(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float best_d2 = 1e8;
    float3 best = float3(LayB.Load(int3(p, 0)).a, 1.0, 0.0);
    [loop] for (int dy = -zone_r; dy <= zone_r; ++dy) {
        float4 t = LayA.Load(int3(low_clamp(p + int2(0, dy)), 0));
        float d2 = t.x * t.x + (float)(dy * dy);
        if (t.x < 1e3 && d2 < best_d2) { best_d2 = d2; best = t.yzw; }
    }
    float dist = min(sqrt(best_d2), 2.0 * zone_radius);
    return float4(best.x, best.y, dist, best.z);
}

// On which side of its nearest step a point is: 1 on the near side, 0 on
// the far side, in between only across the step itself.
float step_side(float aligned, float4 step_map) {
    if (step_map.z >= zone_radius) return 1.0;
    return saturate(0.5 + (aligned - step_map.x) /
                    max(step_map.y, min_height));
}

// ---- ExtH / ExtV: each layer's depth continued across the step ------------
// A layer keeps the aligned depth on its own side and is continued smoothly
// from there on the other (normalized average of its own side): a slope
// stays a slope, and the layers differ only where the depth really jumps.
// LayA = SpanV (aligned in a), LayB = step map.
float4 PS_LayersExtH(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float4 sum = 0.0;
    [loop] for (int dx = -zone_r; dx <= zone_r; ++dx) {
        int3 q = int3(low_clamp(p + int2(dx, 0)), 0);
        float aligned = LayA.Load(q).a;
        float4 sm = LayB.Load(q);
        if (sm.z < zone_radius) {
            float side = step_side(aligned, sm);
            float own_near = smoothstep(0.70, 0.95, side);
            float own_far = 1.0 - smoothstep(0.05, 0.30, side);
            sum += float4(own_near * aligned, own_near,
                          own_far * aligned, own_far);
        }
    }
    return sum / (float)(2 * zone_r + 1);
}

// LayA = ExtH, LayB = SpanV. xy = near layer's and far layer's depth where
// the layer is not on its own side.
float4 PS_LayersExtV(VSOut i) : SV_Target {
    int2 p = int2(i.pos.xy);
    float4 sum = 0.0;
    [loop] for (int dy = -zone_r; dy <= zone_r; ++dy)
        sum += LayA.Load(int3(low_clamp(p + int2(0, dy)), 0));
    sum /= (float)(2 * zone_r + 1);
    float aligned = LayB.Load(int3(p, 0)).a;
    return float4(sum.y > 0.02 ? sum.x / sum.y : aligned,
                  sum.w > 0.02 ? sum.z / sum.w : aligned, sum.y, sum.w);
}

// ---- RefH / RefV: the colour of each side of a step -----------------------
// Weighted mean of the colours that are SURELY near (and surely far), the
// closest counting most. They place a doubtful pixel between its two
// layers (the matte) and continue the far layer under the near one.
// LayA = Base, LayB = SpanV, LayC = step map.
struct Refs { float4 near_sum : SV_Target0; float4 far_sum : SV_Target1; };
float ref_weight(int d) {
    float sigma = max(1.0, (float)ref_r / 2.4);
    return exp(-0.5 * (float)(d * d) / (sigma * sigma));
}

// A side's colour and how well it is known (1 from a twentieth of a texel's
// weight on), premultiplied.
float4 ref_known(float4 sum) {
    float known = saturate(sum.w / 0.05);
    return float4(sum.xyz / max(sum.w, 1e-6) * known, known);
}

// The final passes' reading of it: xyz = colour, w = how well it is known.
float4 ref_colour(Texture2D<float4> refs, float2 uv) {
    float4 r = refs.SampleLevel(linSmp, uv, 0);
    return float4(r.xyz / max(r.w, 1e-4), r.w);
}

Refs PS_LayersRefH(VSOut i) {
    int2 p = int2(i.pos.xy);
    Refs o;
    o.near_sum = 0.0;
    o.far_sum = 0.0;
    [loop] for (int dx = -ref_r; dx <= ref_r; ++dx) {
        int3 q = int3(low_clamp(p + int2(dx, 0)), 0);
        float4 sm = LayC.Load(q);
        if (sm.z < zone_radius) {
            float side = step_side(LayB.Load(q).a, sm);
            float4 c = LayA.Load(q);
            float4 colour = float4(c.x, c.z, c.w, 1.0) * ref_weight(dx);
            if (side >= 0.90) o.near_sum += colour;
            if (side <= 0.10) o.far_sum += colour;
        }
    }
    return o;
}

// LayA = RefH near sums, LayB = RefH far sums. xyz = colour, w = support.
Refs PS_LayersRefV(VSOut i) {
    int2 p = int2(i.pos.xy);
    float4 near_sum = 0.0, far_sum = 0.0;
    [loop] for (int dy = -ref_r; dy <= ref_r; ++dy) {
        int3 q = int3(low_clamp(p + int2(0, dy)), 0);
        float w = ref_weight(dy);
        near_sum += w * LayA.Load(q);
        far_sum += w * LayB.Load(q);
    }
    Refs o;
    o.near_sum = float4(near_sum.xyz / max(near_sum.w, 1e-6), near_sum.w);
    o.far_sum = float4(far_sum.xyz / max(far_sum.w, 1e-6), far_sum.w);
    if (far_free >= 0.5) {
        // Stored multiplied by how well the colour is known, so that the
        // final passes' bilinear tap never mixes in the black -- green, in
        // YUV -- of a texel that has no colour at all.
        o.near_sum = ref_known(near_sum);
        o.far_sum = ref_known(far_sum);
    }
    return o;
}

// ---- final passes ----------------------------------------------------------
// LayA = Align (mean a, mean b), LayB = step map, LayC = Ext,
// LayD = near colour, LayE = far colour.
struct LayerPoint {
    float side;       // 1 near side of the nearest step ... 0 far side
    float dist;       // to that step, low texels
    float near_d;     // nearness of the near layer here
    float far_d;      // nearness of the far layer here
};

LayerPoint layer_point(float2 uv) {
    float2 ab = LayA.SampleLevel(linSmp, uv, 0).xy;
    float aligned = saturate(ab.x * source_luma(uv) + ab.y);
    float4 sm = LayB.SampleLevel(linSmp, uv, 0);
    LayerPoint lp;
    lp.dist = sm.z;
    lp.side = step_side(aligned, sm);
    lp.near_d = aligned;
    lp.far_d = aligned;
    if (sm.z < zone_radius) {
        // Full two-layer treatment up to half the reach, none at the reach:
        // there both layers are the same layer again and the alpha may jump
        // without a seam.
        float contour = (1.0 - smoothstep(0.5 * zone_radius, zone_radius,
                                          sm.z)) * smoothstep(0.0, 1.0, sm.w);
        float2 ext = LayC.SampleLevel(linSmp, uv, 0).xy;
        float own_near = smoothstep(0.70, 0.95, lp.side);
        float own_far = 1.0 - smoothstep(0.05, 0.30, lp.side);
        lp.near_d = aligned + contour * (1.0 - own_near) * (ext.x - aligned);
        lp.far_d = aligned + contour * (1.0 - own_far) * (ext.y - aligned);
    }
    return lp;
}

float3 source_yuv(float2 uv) {
    return float3(SrcY.SampleLevel(linSmp, uv, 0),
                  SrcU.SampleLevel(linSmp, uv, 0),
                  SrcV.SampleLevel(linSmp, uv, 0));
}

// ---- the first port's layers (far_free = 0) ---------------------------------
// The near layer at a source point: its alpha, and its colour freed from
// the background the lens mixed into it. Outside the step itself the side
// decides. Across the step each pixel is placed between the colours of the
// two sides -- exact where they differ, where a misplaced cut would show;
// where they are alike the depth's own estimate is kept, sharpened.
float4 near_layer_v1(float2 uv, LayerPoint lp, float3 picture) {
    if (lp.dist >= zone_radius) return float4(picture, 1.0);
    float alpha = lp.side >= 0.5 ? 1.0 : 0.0;
    if (lp.dist < 0.5 && lp.side > 0.10 && lp.side < 0.90) {
        float4 near_ref = LayD.SampleLevel(linSmp, uv, 0);
        float4 far_ref = LayE.SampleLevel(linSmp, uv, 0);
        if (near_ref.w > 1e-3 && far_ref.w > 1e-3) {
            float3 pic = saturate(picture * plane_scale);
            float3 contrast = near_ref.xyz - far_ref.xyz;
            float energy = dot(contrast, contrast);
            float colour_alpha = saturate(
                dot(pic - far_ref.xyz, contrast) / max(energy, 1.5e-5));
            // 10..30 eight-bit RGB codes, expressed for a YUV difference.
            float trust = smoothstep(0.039, 0.118, sqrt(3.0 * energy));
            float depth_sharp = saturate(0.5 + (lp.side - 0.5) * 4.0);
            alpha = lerp(depth_sharp, colour_alpha, trust);
            float3 freed = (pic - (1.0 - alpha) * far_ref.xyz) /
                           max(alpha, 0.25);
            float3 lo = min(pic, near_ref.xyz) - 0.008;
            float3 hi = max(pic, near_ref.xyz) + 0.008;
            picture = clamp(freed, lo, hi) / plane_scale;
        }
    }
    return float4(picture, alpha);
}

// The far layer at a source point: the picture where the far side is in
// view, continued under the near layer where it is not.
float3 far_layer_v1(float2 uv, LayerPoint lp, float3 picture) {
    if (lp.dist >= zone_radius) return picture;
    float hidden = near_layer_v1(uv, lp, picture).a;
    if (hidden <= 0.05) return picture;
    float4 far_ref = LayE.SampleLevel(linSmp, uv, 0);
    float take = smoothstep(0.05, 0.50, hidden) *
                 smoothstep(1e-3, 0.05, far_ref.w);
    return lerp(picture, far_ref.xyz / plane_scale, take);
}

// ---- the two layers at a source point ---------------------------------------
// Across a soft edge (defocus, hair) the picture is a MIX of the two sides:
// picture = alpha * near + (1 - alpha) * far. The first port freed the near
// layer from the far colour but kept the mix in the far layer while the
// alpha was low: a pixel a quarter covered by dark hair stayed in the far
// layer three fifths as it was, and drew the contour a second time, a thin
// dark line where the near layer had moved away.
//
// Here the two layers share the mix so that they ALWAYS add back to the
// picture where they are not moved apart:
//   low alpha    the far layer is the picture freed from the near side's
//                colour (well conditioned), the near layer is that colour;
//   high alpha   the near layer is the picture freed from the far side's
//                colour, the far layer is the continued background;
//   in between   the same blend of both answers on each layer.
//
// A soft edge is often wider than the depth's step (a defocused seat: forty
// pixels). Beyond the step the colours still say how much of the other side
// a pixel carries; that tail is kept in the matte, up to half a cover and
// fading with the distance to the step, instead of being cut where the step
// ends (a cut tail leaves a line once the far layer is freed).
struct Split {
    float alpha;      // cover of the near layer
    float3 near_c;    // near layer's colour (plane units)
    float3 far_c;     // far layer's colour (plane units)
    float4 background; // normalized far reference and its coverage
};

Split split_layers(float2 uv, LayerPoint lp, float3 picture) {
    Split s;
    s.alpha = 1.0;
    s.near_c = picture;
    s.far_c = picture;
    s.background = 0.0;
    if (lp.dist >= zone_radius) return s;
    s.alpha = lp.side >= 0.5 ? 1.0 : 0.0;
    float4 near_ref = ref_colour(LayD, uv);
    float4 far_ref = ref_colour(LayE, uv);
    s.background = far_ref;
    float3 pic = saturate(picture * plane_scale);
    float3 far_bg = lerp(pic, far_ref.xyz, smoothstep(0.02, 1.0, far_ref.w));
    float tail_reach = min(4.0, 0.75 * zone_radius);
    // How far the two colours can be relied on: the matte fades out with
    // them instead of switching off (a switch is a speck).
    float refs_known = smoothstep(0.02, 0.25, min(near_ref.w, far_ref.w));
    if (refs_known > 0.0 && lp.dist < tail_reach) {
        float3 contrast = near_ref.xyz - far_ref.xyz;
        float energy = dot(contrast, contrast);
        float colour_alpha = saturate(
            dot(pic - far_ref.xyz, contrast) / max(energy, 1.5e-5));
        // 10..30 eight-bit RGB codes, expressed for a YUV difference.
        float trust = smoothstep(0.039, 0.118, sqrt(3.0 * energy));
        float alpha;
        if (lp.dist < 0.5 && lp.side > 0.10 && lp.side < 0.90) {
            float depth_sharp = saturate(0.5 + (lp.side - 0.5) * 4.0);
            alpha = lerp(depth_sharp, colour_alpha, trust);
        } else {
            float allow = trust *
                (1.0 - smoothstep(0.5, tail_reach, lp.dist));
            alpha = s.alpha > 0.5
                ? 1.0 - allow * min(1.0 - colour_alpha, 0.5)
                : allow * min(colour_alpha, 0.5);
        }
        alpha = lerp(s.alpha, alpha, refs_known);
        float3 near_own = clamp(
            (pic - (1.0 - alpha) * far_bg) / max(alpha, 0.3),
            min(pic, near_ref.xyz) - 0.008, max(pic, near_ref.xyz) + 0.008);
        float3 far_own = clamp(
            (pic - alpha * near_ref.xyz) / max(1.0 - alpha, 0.3),
            min(pic, far_bg) - 0.008, max(pic, far_bg) + 0.008);
        float high = smoothstep(0.3, 0.7, alpha);
        s.alpha = alpha;
        s.near_c = lerp(near_ref.xyz, near_own, high) / plane_scale;
        s.far_c = lerp(far_own, far_bg, high) / plane_scale;
    } else if (s.alpha > 0.5) {
        s.far_c = far_bg / plane_scale;
    }
    return s;
}

float3 layer_eye(float2 uvd, float eyeSign) {
    float3 original = source_yuv(uvd);
    if (!in_active_content(uvd)) return original;
    [branch] if (floating_window > 0.5) {
        // A crossed virtual aperture: left edge in L, right edge in R.
        // Fixed within the shot, independent of edge noise and mask cadence.
        float width = project_comfort_disparity(
            max_disp * comfortable_depth_offset(1.0));
        float distance_x = eyeSign > 0.0 ? uvd.x : 1.0 - uvd.x;
        if (distance_x < width) {
            float3 black = plane_scale > 1.5 ?
                float3(64, 512, 512) / 1023.0 : float3(16, 128, 128) / 255.0;
            return black / plane_scale;
        }
    }

    // Until the two solutions meet a split they follow exactly the same
    // trajectory. Test every iteration (including bilinear taps), not just
    // the destination. A single divergence requires the complete far solve.
    float xn = uvd.x, xf = uvd.x;
    bool same = fast_layers > 0.5;
    [unroll] for (int k = 0; k < 4; ++k) {
        float2 q = float2(saturate(xn), uvd.y);
        LayerPoint lp = layer_point(q);
        same = same && lp.near_d == lp.far_d;
        xn = uvd.x - eyeSign * 0.5 * disp_for_nearness(q, lp.near_d);
    }
    float2 un = float2(saturate(xn), uvd.y);
    LayerPoint at_near = layer_point(un);
    [branch] if (same && at_near.dist >= zone_radius) return source_yuv(un);
    [branch] if (same) {
        xf = xn;
    } else {
        [unroll] for (int j = 0; j < 4; ++j) {
            float2 q = float2(saturate(xf), uvd.y);
            xf = uvd.x - eyeSign * 0.5 * disp_for_nearness(q, layer_point(q).far_d);
        }
    }
    float2 uf = float2(saturate(xf), uvd.y);
    float3 eye = 0.0;
    if (far_free < 0.5) {
        float4 near_part = near_layer_v1(un, layer_point(un), source_yuv(un));
        float3 far_part = far_layer_v1(uf, layer_point(uf), source_yuv(uf));
        eye = lerp(far_part, near_part.rgb, near_part.a);
    } else {
        Split near_part = split_layers(un, layer_point(un), source_yuv(un));
        Split far_part = split_layers(uf, layer_point(uf), source_yuv(uf));
        // Only a newly exposed part of the far layer may use memory.
        // The near layer, soft matte and already visible background are fixed.
        float reveal = (1.0 - near_part.alpha) * far_part.alpha *
                       smoothstep(0.25, 1.0, abs(un.x - uf.x) / inv_w);
        // Subsampled chroma and luma do not cover the same foreground
        // fraction. When the old silhouette is uncovered, use the far
        // chroma only if the visible background agrees with its reference.
        // Memory and future samples, when validated, still take priority.
        float3 bg = far_part.background.xyz;
        float3 delta = near_part.far_c * plane_scale - bg;
        float flat = 1.0 - smoothstep(0.015, 0.045, length(delta));
        float clean = smoothstep(0.02, 0.20, reveal) * flat *
                      smoothstep(0.25, 0.95, far_part.background.w);
        far_part.far_c.yz = lerp(far_part.far_c.yz, bg.yz / plane_scale, clean);
        [branch] if (reveal > 0.001 && (temporal_fill != 0 || lookahead_fill != 0)) {
            float dir = un.x < uf.x ? -1.0 : 1.0;
            float2 donor = saturate(float2(un.x + dir * 2.0 * inv_w, uf.y));
            float3 spatial = far_part.far_c;
            float3 recovered = spatial;
            // Do not validate against a donor on the wrong side of a step.
            float donor_d = Geometry.SampleLevel(linSmp, source_to_depth_uv(donor), 0).r;
            float far_d = layer_point(uf).far_d;
            float matches = 1.0 - smoothstep(0.035, 0.10, abs(donor_d - far_d));
            [branch] if (temporal_fill != 0 && matches > 0.0) {
                float4 remembered;
                float trust = validated_plate_trust(uf, donor, dir, remembered);
                // The three far-side taps already validate both colour and
                // contrast. A second veto against the spatial blur would
                // discard the very texture (e.g. stripes) memory restores.
                recovered = lerp(spatial, remembered.xyz, trust);
            }
            [branch] if (lookahead_fill != 0 && matches > 0.0) {
                WarpInfo w = (WarpInfo)0;
                w.fill = reveal;
                w.background_uv = donor;
                w.destination_uv = uf;
                float4 future = lookahead_candidate(w, spatial);
                recovered = lerp(recovered, future.xyz, future.w);
            }
            far_part.far_c = lerp(spatial, recovered, reveal * matches);
        }
        eye = lerp(far_part.far_c, near_part.near_c, near_part.alpha);
    }
    return eye;
}

Eyes2 PS_LayersLuma(VSOut i) {
    Eyes2 o;
    o.L = layer_eye(i.uv, +1.0).x;
    o.R = layer_eye(i.uv, -1.0).x;
    return o;
}

Eyes4 PS_LayersChroma(VSOut i) {
    float3 l = layer_eye(i.uv, +1.0);
    float3 r = layer_eye(i.uv, -1.0);
    Eyes4 o;
    o.UL = l.y; o.VL = l.z;
    o.UR = r.y; o.VR = r.z;
    return o;
}
