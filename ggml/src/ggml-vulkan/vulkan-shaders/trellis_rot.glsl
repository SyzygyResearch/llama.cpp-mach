// Only storage needs 16-bit support. Accumulation and rotations use float32.
layout(constant_id = 0) const uint max_rot = 4096u;
shared float tile[max_rot];

float trellis_sign(uint i) {
    // Little-endian pairs of bytes, with the high bit first inside each byte.
    return ((uint(signs[i >> 4]) >> ((i & 15u) ^ 7u)) & 1u) != 0u ? 1.0 : -1.0;
}

// The power-of-two part of each Hadamard block. Each invocation owns
// both outputs of a butterfly, and the next stage sees all of them.
void trellis_fwht(uint len, uint p2) {
    barrier();
    for (uint h = 1u; h < p2; h <<= 1) {
        for (uint b = gl_LocalInvocationID.x; b < len/2u; b += gl_WorkGroupSize.x) {
            uint j = b + (b & ~(h - 1u));
            float x = tile[j];
            float y = tile[j+h];
            tile[j]   = x + y;
            tile[j+h] = x - y;
        }
        barrier();
    }
}
