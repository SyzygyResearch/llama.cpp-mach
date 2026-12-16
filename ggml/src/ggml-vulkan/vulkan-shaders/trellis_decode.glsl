// Resolve each word separately. A state or an NVFP4 tile can straddle
// the boundary between descriptors, even within one matrix.
uint trellis_code(uint index) {
#ifdef TRELLIS_SPLIT_CODES
    uint cut = uint(codes.length());
    if (index >= cut) {
        return uint(codes_hi[index - cut]);
    }
#endif
    return uint(codes[index]);
}

// A state is a 16-bit window in a circular stream of big-endian bits.
// The two words can straddle the end of a tile or embedding chunk.
uint trellis_state(uint base, uint words, uint bit) {
    uint i = bit >> 4;
    uint j = i + 1u == words ? 0u : i + 1u;
    uint pair = (trellis_code(base + i) << 16) | trellis_code(base + j);
    return bitfieldExtract(pair, 16 - int(bit & 15u), 16);
}

uint trellis_hash(uint state, uint a0, uint a1) {
    return ((state*a0 >> 10) & 63u) + ((state*a1 >> 10) & 63u);
}
