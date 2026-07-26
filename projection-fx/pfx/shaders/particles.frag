#version 330
#include "common.glsl"

in float v_life;
in float v_seed;
out vec4 f_color;

void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d);
    if (r > 0.5) discard;

    // Square-ish sparks rather than soft dots, to match the stylised look.
    float core = smoothstep(0.5, 0.05, r);
    float spark = step(0.35, hash21(floor(gl_PointCoord * 4.0) + v_seed * 91.0));

    vec3 cold = vec3(0.45, 0.85, 1.25);
    vec3 hot  = vec3(1.10, 0.95, 1.30);
    vec3 col = mix(cold, hot, pow(v_life, 2.0));

    float a = core * (0.35 + 0.65 * spark) * v_life;
    f_color = vec4(col * a, a);
}
