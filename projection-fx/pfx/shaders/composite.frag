#version 330
#include "common.glsl"

// Final assembly. Layers are additive over black, because the projector adds
// light — black in the frame means "no light", which is what keeps the room
// dark and the effects reading as emissive.

in vec2 v_uv;
out vec4 f_color;

uniform sampler2D uPortal;
uniform sampler2D uCrack;
uniform sampler2D uVirus;
uniform sampler2D uParticles;
uniform sampler2D uMask;

// Projector UV -> camera UV, with the y-flips already folded in on the CPU.
uniform mat3  uCamFromProj;

uniform vec2  uRes;
uniform float uTime;
uniform float uEnergy;

uniform float uCrackGain;
uniform float uVirusGain;

uniform float uBlock;
uniform float uSplit;
uniform float uScanline;
uniform float uVignette;
uniform float uDither;
uniform int   uGlitchOn;

uniform int   uBodyGate;
uniform float uGateFeather;
uniform int   uHasMask;

uniform float uExposure;
uniform float uLevels;

vec2 camUV(vec2 uv) {
    vec3 c = uCamFromProj * vec3(uv, 1.0);
    return c.xy / (abs(c.z) < 1e-8 ? 1e-8 : c.z);
}

// Whole blocks of the frame jump sideways, scaled by how hard the performer
// is moving. Driving this from motion rather than time is what makes the
// glitch feel caused rather than decorative.
vec2 blockDisplace(vec2 uv, float amount) {
    if (amount <= 0.001) return uv;
    float rows = 24.0;
    float row = floor(uv.y * rows);
    float t = floor(uTime * 14.0);
    float h = hash21(vec2(row, t));
    float on = step(1.0 - amount * 0.55, h);
    float shift = (hash21(vec2(row * 3.1, t)) - 0.5) * 0.09 * amount;
    return uv + vec2(shift * on, 0.0);
}

void main() {
    float energy = clamp(uEnergy, 0.0, 1.0);
    vec2 uv = uGlitchOn == 1 ? blockDisplace(v_uv, uBlock * energy) : v_uv;

    float split = uGlitchOn == 1 ? uSplit * (0.25 + 0.75 * energy) : 0.0;
    vec2 off = vec2(split, 0.0);

    vec3 portal = vec3(
        texture(uPortal, uv + off).r,
        texture(uPortal, uv).g,
        texture(uPortal, uv - off).b
    );

    float crack = texture(uCrack, uv).r;
    float crackR = texture(uCrack, uv + off * 1.2).r;
    float crackB = texture(uCrack, uv - off * 1.2).r;
    vec3 crackCol = vec3(crackR, crack, crackB);
    // Cold line with a small hot core. Keep the white term tight, or every
    // crack blows out into a fat white streak and loses its shape.
    crackCol = crackCol * vec3(0.80, 0.98, 1.30) + pow(crack, 6.0) * vec3(0.85, 0.92, 1.0);
    crackCol *= uCrackGain;

    vec2 cuv = camUV(uv);
    float inCam = step(0.0, cuv.x) * step(cuv.x, 1.0) * step(0.0, cuv.y) * step(cuv.y, 1.0);
    float b = texture(uVirus, clamp(cuv, 0.0, 1.0)).g * inCam;
    // Ramp: dim sickly green at the growing edge, cyan in the body, white at peak.
    vec3 virus = vec3(0.0);
    virus += smoothstep(0.06, 0.22, b) * vec3(0.10, 0.55, 0.28);
    virus += smoothstep(0.20, 0.42, b) * vec3(0.06, 0.55, 0.60);
    virus += smoothstep(0.38, 0.60, b) * vec3(0.55, 0.85, 0.70);
    virus *= uVirusGain;

    vec4 parts = texture(uParticles, uv);

    vec3 col = portal + crackCol + virus + parts.rgb;

    if (uBodyGate == 1 && uHasMask == 1) {
        float m = texture(uMask, clamp(cuv, 0.0, 1.0)).r * inCam;
        col *= smoothstep(0.5 - uGateFeather, 0.5 + uGateFeather, m);
    }

    if (uGlitchOn == 1) {
        float scan = 0.5 + 0.5 * sin(v_uv.y * uRes.y * 1.7 + uTime * 3.0);
        col *= 1.0 - uScanline * scan;
    }

    col *= uExposure;

    vec2 vc = (v_uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
    col *= 1.0 - uVignette * smoothstep(0.35, 0.95, length(vc));

    // Dither before quantising, so the posterise reads as deliberate stepping
    // rather than banding artefacts.
    float d = (hash21(v_uv * uRes + fract(uTime)) - 0.5) * uDither;
    col += d;

    if (uLevels > 1.0) {
        col = floor(max(col, 0.0) * uLevels + 0.5) / uLevels;
    }

    f_color = vec4(max(col, 0.0), 1.0);
}
