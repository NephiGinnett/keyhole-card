#version 330
#include "common.glsl"

// Effect 3: screen crack.
//
// Feedback pass. Each impact grows a set of radial shards outward from the
// strike point; the result is max-blended into the previous frame so cracks
// persist and then decay, rather than being redrawn from nothing.
//
// The shards are found by sector rather than by looping over every shard:
// the pixel's angle picks which shard could possibly be nearest, and only that
// sector and its two neighbours are evaluated. That is 3 tests per impact
// instead of ~11, which is what keeps 8 simultaneous impacts affordable.

in vec2 v_uv;
out vec4 f_color;

uniform sampler2D uPrev;
uniform vec2  uRes;
uniform float uDecay;

#define MAX_IMPACTS 8
uniform int   uCount;
uniform vec2  uPos[MAX_IMPACTS];
uniform float uAge[MAX_IMPACTS];
uniform float uSeed[MAX_IMPACTS];
uniform float uStr[MAX_IMPACTS];

uniform int   uShards;
uniform float uGrowth;
uniform float uMaxLen;

// Distance from a point to one shard, in units of the shard's own width.
//
// The centreline is deliberately not straight: it is a piecewise-linear walk
// whose offset re-randomises every ~14% of the shard length, plus a quadratic
// drift. Straight rays read as a sparkle or a starburst; glass fractures
// change direction every few centimetres, and this is what sells it as a
// crack rather than a firework.
float shardDist(vec2 rel, float theta, float len, float curve, float width, float key) {
    float r = length(rel);
    float a = atan(rel.y, rel.x);
    float da = a - theta;
    da = atan(sin(da), cos(da));          // wrap to [-PI, PI]

    float along = r * cos(da);
    float perp  = r * sin(da);
    if (along < -0.002 || along > len) return 1e6;

    float stepLen = max(len * 0.14, 1e-4);
    float seg = floor(along / stepLen);
    float f = fract(along / stepLen);
    f = f * f * (3.0 - 2.0 * f);
    float h1 = hash21(vec2(seg, key)) - 0.5;
    float h2 = hash21(vec2(seg + 1.0, key)) - 0.5;
    float off = mix(h1, h2, f) * len * 0.13;
    off += curve * along * along * 0.9;

    float taper = 1.0 - along / max(len, 1e-5);
    return abs(perp - off) / max(width * (0.30 + 0.70 * taper), 1e-5);
}

float impactCrack(vec2 p, vec2 c, float age, float seed, float str) {
    vec2 d = p - c;
    float r = length(d);
    if (r > uMaxLen * 1.2) return 0.0;

    float a = atan(d.y, d.x);
    // Fast at the moment of impact, asymptotically stalling: cracks race out
    // then stop, they do not creep at constant speed.
    float grow = 1.0 - exp(-age * uGrowth);
    float len = uMaxLen * str * grow;
    if (len < 1e-4) return 0.0;

    float n = float(uShards);
    float sector = TAU / n;
    float k = floor((a + PI) / sector);

    float best = 1e6;
    for (int o = -1; o <= 1; o++) {
        float kk = mod(k + float(o), n);
        vec3 h = hash23(vec2(kk, seed));
        float key = kk * 7.31 + seed;
        // Uneven sector spacing and wildly uneven lengths: an evenly spread
        // fan of equal-length shards is the tell-tale of a procedural pattern.
        float theta = (kk + 0.5) * sector - PI + (h.x - 0.5) * sector * 0.85;
        float lenK = len * (0.30 + 0.70 * h.y * h.y);
        float curve = (h.z - 0.5) * 1.1;
        best = min(best, shardDist(d, theta, lenK, curve, 0.0020, key));

        // One branch per sector, thrown off partway along the main shard.
        float bstart = lenK * (0.30 + 0.35 * h.z);
        if (r > bstart * 0.8) {
            float bth = theta + (h.z - 0.5) * 1.2 + curve * bstart * bstart * 0.9;
            float blen = lenK * (0.25 + 0.30 * h.x);
            vec2 origin = c + vec2(cos(theta), sin(theta)) * bstart;
            best = min(best, shardDist(p - origin, bth, blen, curve * 0.5, 0.0014, key + 3.7));
        }
    }

    float line = exp(-best * best * 2.4);
    // A short bright flash right at the strike point.
    float flash = exp(-r * r / 0.00025) * exp(-age * 9.0);
    return clamp(line * (0.6 + 0.4 * str) + flash, 0.0, 1.5);
}

void main() {
    vec2 asp = vec2(uRes.x / uRes.y, 1.0);
    vec2 p = v_uv * asp;

    float prev = texture(uPrev, v_uv).r * uDecay;
    float cur = 0.0;
    for (int i = 0; i < MAX_IMPACTS; i++) {
        if (i >= uCount) break;
        cur = max(cur, impactCrack(p, uPos[i] * asp, uAge[i], uSeed[i], uStr[i]));
    }

    f_color = vec4(max(prev, cur), 0.0, 0.0, 1.0);
}
