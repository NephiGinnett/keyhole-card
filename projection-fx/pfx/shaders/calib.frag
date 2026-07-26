#version 330
#include "common.glsl"

// Calibration targets. Drawn in projector space with no tracking involved:
// these four crosses are ground truth, and the job is to record where the
// camera sees a fingertip placed on each one.

in vec2 v_uv;
out vec4 f_color;

uniform vec2  uRes;
uniform vec2  uTargets[4];
uniform int   uActive;
uniform int   uCaptured;   // bitmask of targets already recorded
uniform float uTime;

float cross_shape(vec2 p, vec2 c, float arm, float w) {
    vec2 d = abs(p - c);
    float h = max(d.x - arm, d.y - w);
    float v = max(d.y - arm, d.x - w);
    return min(h, v);
}

void main() {
    vec2 asp = vec2(uRes.x / uRes.y, 1.0);
    vec2 p = v_uv * asp;
    vec3 col = vec3(0.0);

    for (int i = 0; i < 4; i++) {
        vec2 c = uTargets[i] * asp;
        bool done = (uCaptured & (1 << i)) != 0;
        bool isActive = (i == uActive);

        float d = cross_shape(p, c, 0.055, 0.0022);
        float shape = smoothstep(0.0015, 0.0, d);

        float ringD = abs(length(p - c) - 0.028) - 0.0018;
        shape = max(shape, smoothstep(0.0015, 0.0, ringD));

        vec3 tint = done ? vec3(0.15, 0.55, 0.25)
                         : (isActive ? vec3(0.30, 0.95, 1.25) : vec3(0.16, 0.20, 0.26));
        float pulse = isActive ? (0.65 + 0.35 * sin(uTime * 5.0)) : 1.0;
        col += shape * tint * pulse;

        if (isActive) {
            float dot_ = smoothstep(0.006, 0.0, length(p - c));
            col += dot_ * vec3(1.0, 1.0, 1.0);
        }
    }

    f_color = vec4(col, 1.0);
}
