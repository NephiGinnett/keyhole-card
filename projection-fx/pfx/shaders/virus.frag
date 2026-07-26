#version 330
#include "common.glsl"

// Effect 4: virus spreading across the body silhouette.
//
// Gray-Scott reaction-diffusion. Two chemicals: A is the substrate, B is the
// infection. B consumes A and reproduces, so a single seed point spreads
// outward in the mottled, dividing way that reads as organic growth.
//
// This pass runs in CAMERA space, not projector space, because the silhouette
// mask it is confined to comes from the camera. The composite pass maps it back
// through the inverse homography.

in vec2 v_uv;
out vec4 f_color;

uniform sampler2D uPrev;      // rg = A, B
uniform sampler2D uMask;      // silhouette, r channel
uniform vec2  uTexel;

uniform float uFeed;
uniform float uKill;
uniform float uDA;
uniform float uDB;
uniform float uDt;
uniform float uHeal;

#define MAX_SEEDS 8
uniform int   uSeedCount;
uniform vec2  uSeed[MAX_SEEDS];
uniform float uSeedR;
uniform int   uHasMask;

vec2 lap9() {
    vec2 c = texture(uPrev, v_uv).rg;
    vec2 sum = -1.0 * c;
    sum += 0.20 * texture(uPrev, v_uv + vec2( uTexel.x, 0.0)).rg;
    sum += 0.20 * texture(uPrev, v_uv + vec2(-uTexel.x, 0.0)).rg;
    sum += 0.20 * texture(uPrev, v_uv + vec2(0.0,  uTexel.y)).rg;
    sum += 0.20 * texture(uPrev, v_uv + vec2(0.0, -uTexel.y)).rg;
    sum += 0.05 * texture(uPrev, v_uv + uTexel).rg;
    sum += 0.05 * texture(uPrev, v_uv - uTexel).rg;
    sum += 0.05 * texture(uPrev, v_uv + vec2( uTexel.x, -uTexel.y)).rg;
    sum += 0.05 * texture(uPrev, v_uv + vec2(-uTexel.x,  uTexel.y)).rg;
    return sum;
}

void main() {
    vec2 ab = texture(uPrev, v_uv).rg;
    float A = ab.x, B = ab.y;

    float mask = (uHasMask == 1) ? texture(uMask, v_uv).r : 1.0;

    vec2 L = lap9();
    // Slight spatial variation in feed keeps the pattern from looking tiled.
    float feed = uFeed + (vnoise(v_uv * 9.0) - 0.5) * 0.004;

    float reaction = A * B * B;
    A += (uDA * L.x - reaction + feed * (1.0 - A)) * uDt;
    B += (uDB * L.y + reaction - (feed + uKill) * B) * uDt;
    B *= uHeal;

    for (int i = 0; i < MAX_SEEDS; i++) {
        if (i >= uSeedCount) break;
        float d = distance(v_uv, uSeed[i]);
        float s = smoothstep(uSeedR, uSeedR * 0.35, d);
        B = max(B, s);
        A = min(A, mix(1.0, 0.25, s));
    }

    // Outside the body the infection has nothing to grow on. Hard-clearing here
    // (rather than just masking at draw time) stops it crawling through the
    // background and reappearing on the far side of a limb.
    if (mask < 0.45) {
        A = 1.0;
        B = 0.0;
    }

    f_color = vec4(clamp(A, 0.0, 1.0), clamp(B, 0.0, 1.0), 0.0, 1.0);
}
