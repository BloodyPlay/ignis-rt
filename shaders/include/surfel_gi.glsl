#ifndef SURFEL_GI_GLSL
#define SURFEL_GI_GLSL

// One world-space cell stores diffuse incident radiance (irradiance / pi).
// Layout: 64-bit key + 4 atomic uints + 3 resolved floats and packed history.
// Resolve runs separately, so a ray never reads another ray's partial result.
const uint GI_INVALID = 0xffffffffu;
const uint GI_MAX_BATCH = 8192u;
const float GI_FIXED = 4096.0;

uint giMix(uint v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

// Dither the grid lookup across frames. Keeping surface orientation, material
// and instance in the key limits cross-wall and cross-object light leaks.
uint64_t giKey(vec3 P, vec3 N, uint instance, uint material, uint seed, out vec3 anchor) {
    float base = max(cam.sharcSceneScale, 0.01);
    float dist = distance(P, cam.viewInverse[3].xyz);
    float level = floor(log2(max(1.0, dist / (base * 96.0))));
    float cellSize = base * exp2(level);
    uint h = giMix(seed);
    vec3 jitter = vec3(uvec3(h, h >> 10, h >> 20) & 1023u) / 1024.0 - 0.5;
    // Tangential jitter smooths cell boundaries without alternating layers
    // on a flat floor at e.g. z == 0.
    jitter -= N * dot(N, jitter);
    ivec3 cellCoord = ivec3(floor(P / cellSize + jitter * 0.8));
    uvec3 cell = uvec3(cellCoord);
    uvec3 n = uvec3(clamp(round(N * 7.0) + 7.0, vec3(0), vec3(14)));
    // Every sample sharing a key must test exactly the same world point,
    // including samples on a single floor mesh split by a thin partition.
    anchor = (vec3(cellCoord) + 0.5 + (vec3(n) - 7.0) * (0.65 / 7.0)) * cellSize;
    uint orientation = n.x | (n.y << 4) | (n.z << 8) | (uint(level) << 12);
    uint a = giMix(cell.x * 0x8da6b343u ^ cell.y * 0xd8163841u ^ cell.z * 0xcb1ab31fu);
    uint b = giMix(instance * 0x9e3779b9u ^ material * 0x7f4a7c15u ^ orientation);
    uint lo = giMix(a ^ b);
    uint hi = giMix(cell.x + 3329u * cell.y + 17431u * cell.z + 7573u * b);
    return (uint64_t(hi) << 32) | uint64_t(lo | 1u);
}

// Offset along the facing triangle normal, never a perturbed shading normal.
// The previous fixed 2 mm offset could start rays behind a nearby wall.
float surfaceBias(vec3 P) {
    vec3 a = abs(P);
    return max(0.00001, max(a.x, max(a.y, a.z)) * 0.000001);
}

// A small fixed bucket bounds work when full. Keep searching past an empty
// slot because the resolve pass independently retires stale entries.
uint giAcquire(uint64_t key, uint capacity) {
    uint start = uint(key >> 1) & (capacity - 1u);
    uint vacant = GI_INVALID;
    for (uint i = 0u; i < 4u; ++i) {
        uint slot = (start + i) & (capacity - 1u);
        uint64_t found = atomicAdd(_surfelHashEntries.keys[slot], uint64_t(0));
        if (found == key) return slot;
        if (found == uint64_t(0) && vacant == GI_INVALID) vacant = slot;
    }
    if (vacant == GI_INVALID) return GI_INVALID;
    uint64_t old = atomicCompSwap(_surfelHashEntries.keys[vacant], uint64_t(0), key);
    return (old == uint64_t(0) || old == key) ? vacant : GI_INVALID;
}

uint giVisibleSlot(vec3 P, vec3 N, vec3 Ng, uint instance, uint material, uint seed, uint capacity) {
    vec3 anchor;
    uint64_t key = giKey(P, N, instance, material, seed, anchor);
    vec3 from = P + Ng * surfaceBias(P);
    vec3 segment = anchor - from;
    if (dot(segment, Ng) <= 0.0) return GI_INVALID;
    // Traversal in segment coordinates (t = 1 at the anchor). Even a
    // transparent occluder conservatively falls back to actual path tracing.
    rayQueryEXT check;
    rayQueryInitializeEXT(check, topLevelAS,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        0xff, from, 0.0, segment, 1.0);
    while (rayQueryProceedEXT(check)) {}
    if (rayQueryGetIntersectionTypeEXT(check, true) != gl_RayQueryCommittedIntersectionNoneEXT)
        return GI_INVALID;
    return giAcquire(key, capacity);
}

vec4 giRead(uint slot, uint capacity) {
    if (slot == GI_INVALID) return vec4(0);
    uint i = (capacity + slot) * 4u;
    uint meta = _surfelData.data[i + 3u];
    float weight = min(float(meta & 65535u) / 12.0, 1.0);
    weight *= 1.0 - smoothstep(4.0, 24.0, float(meta >> 16));
    return vec4(uintBitsToFloat(_surfelData.data[i]),
                uintBitsToFloat(_surfelData.data[i+1u]),
                uintBitsToFloat(_surfelData.data[i+2u]), weight);
}

struct GIRecord {
    uint slot;
    vec3 before;
    vec3 gain;
};

void giWrite(GIRecord rec, vec3 endValue) {
    if (rec.slot == GI_INVALID) return;
    vec3 incident = (endValue - rec.before) / max(rec.gain, vec3(0.0001));
    if (any(isnan(incident)) || any(isinf(incident))) return;
    // Bound a batch to 8192 * 64 * 4096 per component, below UINT_MAX.
    uint i = rec.slot * 4u;
    if (atomicAdd(_surfelData.data[i + 3u], 1u) >= GI_MAX_BATCH) return;
    uvec3 v = uvec3(round(clamp(incident, vec3(0.0), vec3(64.0)) * GI_FIXED));
    atomicAdd(_surfelData.data[i], v.x);
    atomicAdd(_surfelData.data[i+1u], v.y);
    atomicAdd(_surfelData.data[i+2u], v.z);
}

#endif
