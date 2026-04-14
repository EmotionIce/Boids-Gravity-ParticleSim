// Author: Etienne Izoard (2356505)
//
// Vertex shader for point-rendered particles.
// The particle colour is derived from the per-particle species ID.
#version 450

// Push constants are shared with the compute passes to keep one consistent layout.
// This vertex shader only uses the model-view-projection matrix.
layout(push_constant) uniform PushStruct {
    mat4 mvp;
    vec4 pos;
    float dT;
    float friction;
    float forceStrength;
    float gravity;
    float cohWeight;
    float alignWeight;
    float sepWeight;
    uint boundsMode;
    float obstaclePadding;
    float obstacleRestitution;
    uint debugSdf;
    uint pad0;
} p;

// The graphics and compute pipelines use a shared descriptor set layout.
// This shader only reads the alive mask, positions, and species IDs.
layout(binding = 0) buffer Alive {uint gAlive[];};
layout(binding = 1) buffer PosLife {vec4 gPosLife[];};
layout(binding = 2) buffer VelMass {vec4 gVelMass[];};
layout(binding = 3) readonly buffer TriangleSoup {vec4 gTriangleSoup[];};
layout(binding = 4) uniform sampler3D gForceFieldSampler;
layout(binding = 14) uniform sampler3D gObstacleSdfSampler;

// Integer species ID per particle (one entry per particle).
// Used for colour-coding during rendering.
layout(binding = 7) buffer Species { uint gSpecies[]; };

layout(location = 0) out vec3 color;

// Per-species colour palette (species 0..3). Out-of-range IDs are clamped.
const vec3 palette[4] = vec3[4](
    vec3(0.8, 0.1, 0.1),  // species 0: red
    vec3(0.1, 0.8, 0.1),  // species 1: green
    vec3(0.1, 0.1, 0.8),  // species 2: blue
    vec3(0.8, 0.8, 0.1)   // species 3: yellow
);

void main() {
    uint i = gl_VertexIndex;
    gl_PointSize = 3.f;
    if (gAlive[i] == 0) {
        gl_Position = vec4(0.f / 0.f);
        return;
    }
    vec4 posLife = gPosLife[i];

    // Fetch species ID for this particle. Clamp to [0,3] to avoid out of bounds.
    uint species = gSpecies[i];
    int s = int(species);
    s = clamp(s, 0, 3);
    color = palette[s];


    gl_Position = p.mvp * vec4(posLife.xyz, 1);
}