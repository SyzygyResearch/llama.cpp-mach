// A state is a 16-bit window in a circular stream of big-endian bits.
// The two words can straddle the end of a tile or embedding chunk.
uint trellis_state(uint base, uint words, uint bit) {
    uint i = bit >> 4;
    uint j = i + 1u == words ? 0u : i + 1u;
    uint pair = (uint(codes[base + i]) << 16) | uint(codes[base + j]);
    return bitfieldExtract(pair, 16 - int(bit & 15u), 16);
}

uint trellis_hash(uint state, uint a0, uint a1) {
    return ((state*a0 >> 10) & 63u) + ((state*a1 >> 10) & 63u);
}
