// SPDX-License-Identifier: GPL-3.0-only
// PRPLL operates on centered integers in a transposed variable-width layout.
// The pack tile writes both operands directly in that layout. The native
// inverse transposition restores logical digit order before unpacking.

#define PRPLL_BLOCK 128u
#define PRPLL_BLOCKS ((PRPLL_LENGTH + PRPLL_BLOCK - 1) / PRPLL_BLOCK)
#define PRPLL_RESOLVE_LANES 64u
#define PRPLL_PACK_TILE 16u
#define PRPLL_PACK_ROWS 4u

static uint bit_start(uint digit) {
    return ecm_ntt_div_word((ulong)digit * PRPLL_EXPONENT + PRPLL_LENGTH - 1, PRPLL_LENGTH);
}

static ulong bit_mask(uint bits) {
    return ((ulong)1 << bits) - 1;
}

static ulong input_digit(__global const ulong* limbs, uint bit, uint bits) {
    const uint shift = bit & 31u;
    limbs += bit >> 5;
    ulong value = (uint)limbs[0] >> shift;
    if (shift + bits > 32) value |= (ulong)(uint)limbs[1] << (32 - shift);
#if PRPLL_EXPONENT > PRPLL_LENGTH * 33u
    if (shift + bits > 64) value |= (ulong)(uint)limbs[2] << (64 - shift);
#endif
    return value & bit_mask(bits);
}

static int input_state(__global const ulong* limbs, uint digit) {
    const uint bit = bit_start(digit);
    const uint bits = bit_start(digit + 1) - bit;
    ulong midpoint = (ulong)1 << (bits - 1);
    ulong value = input_digit(limbs, bit, bits);
    return value == midpoint - 1 ? -1 : value >= midpoint;
}

__kernel void prpll_pack_summary(__global int* summary,
                                __global const ulong* a, ulong offset_a,
                                __global const ulong* b, ulong offset_b) {
    const uint right = get_global_id(1);
    __global const ulong* input = right ? b + offset_b : a + offset_a;
    summary += right * PRPLL_BLOCKS;
    uint block = get_global_id(0);
    uint first = block * PRPLL_BLOCK;
    if (first >= PRPLL_LENGTH) return;
    int state = -1;
    for (uint digit = min(first + PRPLL_BLOCK, PRPLL_LENGTH); digit > first && state < 0;)
        state = input_state(input, --digit);
    summary[block] = state;
}

__attribute__((reqd_work_group_size(PRPLL_RESOLVE_LANES, 1, 1)))
__kernel void prpll_resolve(__global int* summary) {
    __local int chunk_state[PRPLL_RESOLVE_LANES];
    summary += get_global_id(1) * PRPLL_BLOCKS;
    const uint lane = get_local_id(0);
    const uint chunk = (PRPLL_BLOCKS + PRPLL_RESOLVE_LANES - 1) / PRPLL_RESOLVE_LANES;
    const uint first = lane * chunk;
    const uint end = min(first + chunk, PRPLL_BLOCKS);
    int last = -1;
    for (uint block = end; block > first && last < 0;) last = summary[--block];
    chunk_state[lane] = last;
    barrier(CLK_LOCAL_MEM_FENCE);

    int incoming = -1;
    for (uint step = 1; step <= PRPLL_RESOLVE_LANES && incoming < 0; ++step)
        incoming = chunk_state[(lane + PRPLL_RESOLVE_LANES - step) % PRPLL_RESOLVE_LANES];
    if (incoming < 0) incoming = 0;
    for (uint block = first; block < end; ++block) {
        int next = summary[block];
        summary[block] = incoming;
        if (next >= 0) incoming = next;
    }
}

static int incoming_digit(__global const ulong* input, __global const int* summary, uint digit) {
    uint block = digit / PRPLL_BLOCK;
    int carry = -1;
    for (uint previous = digit; previous > block * PRPLL_BLOCK && carry < 0;)
        carry = input_state(input, --previous);
    return carry < 0 ? summary[block] : carry;
}

// This is the logical-pair mapping used by PRPLL's transpose.cl.
static uint logical_pair(uint x, uint row) {
#if PRPLL_RADIX > 1
    const uint height = PRPLL_HEIGHT / PRPLL_RADIX;
    const uint plane = PRPLL_WIDTH * height;
    const uint q = x * height + row % height;
    return q + plane * ((row % PRPLL_RADIX + PRPLL_RADIX - q % PRPLL_RADIX)
                        * PRPLL_PFA_LINV % PRPLL_RADIX);
#else
    return x * PRPLL_HEIGHT + row;
#endif
}

static long2 centered_pair(__global const ulong* input, __global const int* summary, uint digit) {
    const uint first = bit_start(digit);
    const uint middle = bit_start(digit + 1);
    const uint end = bit_start(digit + 2);
    const ulong base_x = (ulong)1 << (middle - first);
    const ulong base_y = (ulong)1 << (end - middle);
    const ulong x = input_digit(input, first, middle - first) + incoming_digit(input, summary, digit);
    const bool high_x = x >= (base_x >> 1);
    const ulong y = input_digit(input, middle, end - middle) + high_x;
    return (long2)((long)x - (high_x ? (long)base_x : 0),
                   (long)y - (y >= (base_y >> 1) ? (long)base_y : 0));
}

__attribute__((reqd_work_group_size(PRPLL_PACK_TILE * PRPLL_PACK_ROWS, 1, 1)))
__kernel void prpll_pack(__global const int* summary,
                        __global long2* left, __global long2* right,
                        __global const ulong* a, ulong offset_a,
                        __global const ulong* b, ulong offset_b) {
    const uint operand = get_global_id(1);
    __global const ulong* input = operand ? b + offset_b : a + offset_a;
    __global long2* output = operand ? right : left;
    summary += operand * PRPLL_BLOCKS;
    __local long2 tile[PRPLL_PACK_TILE][PRPLL_PACK_TILE + 1];
    const uint tile_id = get_group_id(0);
    const uint row0 = (tile_id % (PRPLL_HEIGHT / PRPLL_PACK_TILE)) * PRPLL_PACK_TILE;
    const uint x0 = (tile_id / (PRPLL_HEIGHT / PRPLL_PACK_TILE)) * PRPLL_PACK_TILE;
    const uint lane = get_local_id(0);
    const uint x = lane / PRPLL_PACK_TILE;
    const uint row = lane % PRPLL_PACK_TILE;
    for (uint i = 0; i < PRPLL_PACK_TILE; i += PRPLL_PACK_ROWS) {
        const uint digit = 2 * logical_pair(x0 + x + i, row0 + row);
        tile[x + i][row] = centered_pair(input, summary, digit);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = 0; i < PRPLL_PACK_TILE; i += PRPLL_PACK_ROWS)
        output[(row0 + x + i) * PRPLL_WIDTH + x0 + row] = tile[row][x + i];
}

__kernel void prpll_unpack_summary(__global int* summary, __global const long* digits) {
    uint block = get_global_id(0);
    uint first = block * PRPLL_BLOCK;
    if (first >= PRPLL_LENGTH) return;
    int state = -1;
    for (uint digit = min(first + PRPLL_BLOCK, PRPLL_LENGTH); digit > first && state < 0;) {
        long word = digits[--digit];
        if (word) state = word < 0;
    }
    summary[block] = state;
}

static ulong output_digit(__global const long* digits, __global const int* summary, uint digit, uint bits) {
    uint block = digit / PRPLL_BLOCK;
    int borrow = -1;
    for (uint previous = digit; previous > block * PRPLL_BLOCK && borrow < 0;) {
        long word = digits[--previous];
        if (word) borrow = word < 0;
    }
    if (borrow < 0) borrow = summary[block];
    return (ulong)(digits[digit] - borrow) & bit_mask(bits);
}

__kernel void prpll_unpack(__global ulong* limbs, ulong offset, __global const int* summary,
                          __global const long* digits) {
    uint limb = get_global_id(0);
    uint bit = limb * 32;
    if (bit >= PRPLL_EXPONENT) return;
    uint end = min(bit + 32, PRPLL_EXPONENT);
    uint digit = ecm_ntt_div_word((ulong)bit * PRPLL_LENGTH, PRPLL_EXPONENT);
    ulong value = 0;
    while (bit < end) {
        uint first = bit_start(digit);
        uint last = bit_start(digit + 1);
        uint count = min(last, end) - bit;
        ulong word = output_digit(digits, summary, digit, last - first);
        value |= ((word >> (bit - first)) & bit_mask(count)) << (bit & 31);
        bit += count;
        ++digit;
    }
    limbs[offset + limb] = value;
}
