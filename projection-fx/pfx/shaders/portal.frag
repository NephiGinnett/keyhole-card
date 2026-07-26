#version 330
#include "common.glsl"

// Effect 1: between-fingers static portal.
// Effect 2 (the static ring the arm reaches through) shares this pass, since
// both are stateless overlays drawn in projector space.

in vec2 v_uv;
out vec4 f_color;

uniform vec2  uRes;
uniform float uTime;

#define MAX_PORTALS 4
uniform int   uCount;
uniform vec2  uA[MAX_PORTALS];
uniform vec2  uB[MAX_PORTALS];
uniform float uS[MAX_PORTALS];

uniform float uRadiusScale;
uniform float uSizeScale;
uniform float uNoiseScale;
uniform float uAberration;
uniform float uRim;
uniform float uGain;

uniform int   uRingOn;
uniform vec2  uRingC;
uniform float uRingR;
uniform float uRingT;
uniform float uRingGain;

// Blocky, channel-split TV static. Quantising time makes it stutter at ~24 Hz
// instead of shimmering smoothly, which reads as broken signal rather than fog.
vec3 staticField(vec2 p, float t, float scale, float aberr) {
    float tq = floor(t * 24.0);
    vec2 g = floor(p * scale);
    float r = hash21(g + vec2(tq * 13.7, 0.0));
    float gch = hash21(g + vec2(aberr * scale * 60.0, tq * 7.1));
    float b = hash21(g - vec2(aberr * scale * 60.0, tq * 3.3));
    vec3 c = vec3(r, gch, b);

    // Horizontal tear bands: whole scanlines jump sideways for a frame.
    float band = step(0.82, hash21(vec2(floor(p.y * 90.0), floor(t * 11.0))));
    vec2 pt = p + vec2(band * 0.03, 0.0);
    float tear = hash21(floor(pt * scale * 0.5) + tq);
    c = mix(c, vec3(tear), band * 0.6);

    return c;
}

void main() {
    vec2 asp = vec2(uRes.x / uRes.y, 1.0);
    vec2 p = v_uv * asp;
    vec3 col = vec3(0.0);

    for (int i = 0; i < MAX_PORTALS; i++) {
        if (i >= uCount) break;
        vec2 a = uA[i] * asp;
        vec2 b = uB[i] * asp;
        float s = uS[i];
        // Grow the tear about its own centre. The literal gap between two
        // fingertips is small on camera; this is the knob that decides how
        // much bigger than the hand the portal reads on the wall.
        vec2 mid = (a + b) * 0.5;
        a = mid + (a - mid) * uSizeScale;
        b = mid + (b - mid) * uSizeScale;

        float span = length(b - a);
        if (span < 1e-4) continue;

        float r = span * uRadiusScale;
        float d = sdSegment(p, a, b) - r;

        // Chew the edge with noise so the tear is ragged, not a clean capsule.
        float chew = (fbm(p * 26.0 + uTime * 0.6) - 0.5) * r * 0.55;
        d += chew;

        float edge = 0.004 + r * 0.10;
        float inside = smoothstep(0.0, -edge, d);
        if (inside <= 0.001) continue;

        vec3 st = staticField(p, uTime + float(i) * 3.17, uNoiseScale, uAberration);
        // Cold core, magenta/cyan fringing at the channel offsets.
        vec3 body = st * vec3(0.62, 0.86, 1.15);
        body += vec3(0.35, 0.0, 0.45) * pow(st.b, 3.0);

        // Depth: darken toward the centre so it reads as an opening, not a patch.
        float depth = smoothstep(-r * 1.1, 0.0, d);
        body *= mix(0.55, 1.0, depth);

        float rim = smoothstep(edge * 2.2, 0.0, abs(d)) * uRim;
        body += rim * vec3(0.55, 0.95, 1.25);

        col += body * inside * s * uGain;
    }

    if (uRingOn == 1) {
        vec2 c = uRingC * asp;
        float d = abs(length(p - c) - uRingR) - uRingT;
        float ring = smoothstep(0.006, 0.0, d);
        if (ring > 0.001) {
            float ang = atan(p.y - c.y, p.x - c.x);
            // Charge crawls around the ring so a static shape still feels live.
            float crawl = hash21(vec2(floor(ang * 24.0), floor(uTime * 18.0)));
            vec3 st = staticField(p, uTime * 1.3, uNoiseScale * 0.7, uAberration);
            vec3 body = mix(vec3(0.30, 0.55, 0.75), st * vec3(0.7, 1.0, 1.3), 0.65);
            body *= 0.55 + 0.85 * crawl;
            col += body * ring * uRingGain;
        }
    }

    f_color = vec4(col, 1.0);
}
