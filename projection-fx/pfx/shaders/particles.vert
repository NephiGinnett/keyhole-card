#version 330

// Burst particles for effect 2 (reaching through the ring). Positions are
// integrated on the CPU in numpy — a few hundred points is nothing, and it
// keeps the spawn logic next to the trigger logic where it can be read.

in vec2  in_pos;
in float in_life;   // 1 at spawn -> 0 at death
in float in_seed;

out float v_life;
out float v_seed;

uniform float uSize;

void main() {
    v_life = in_life;
    v_seed = in_seed;
    gl_Position = vec4(in_pos * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = max(uSize * (0.35 + 0.65 * in_life), 1.0);
}
