// Shared by the two rotations and the packed matrix multiply. The slot
// number in scratch starts at zero again for every chunk of a large batch.
layout(push_constant) uniform Parameters {
    uint n, m, n_part, n_used, n_x;
    uint ids_s0, ids_s1, ids_off;
    uint x_s1, x_s2, x_off;
    uint has_io, rbs_g;
    uint first, z_off, rot;
};

layout(binding = 0) readonly buffer Desc { uint desc[]; };
layout(binding = 1) readonly buffer Ids  { uint ids[]; };
layout(binding = 2) buffer Scratch { float scr[]; };

const uint KIND_NVFP4 = 2u;
const uint KIND_VHASH = 3u;

uint expert(uint slot) {
    return ids_s0 == 0u ? 0u : ids[ids_off + (slot % n_used)*ids_s0 + (slot/n_used)*ids_s1];
}
