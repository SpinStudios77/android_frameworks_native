/*
 * Copyright (C) 2026 The LineageOS Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The block layouts are described in the ETC2 chapter of the Khronos Data Format Specification.
// Of the five ways to store colours three are used: two base colours with 4 bits per channel, with
// 5 bits and a difference, and a plane through the block for smooth gradients.

#include "etc2_encoder.h"

#if defined(__ARM_NEON)

#include <arm_neon.h>
#include <string.h>

#include <algorithm>

namespace android {
namespace gles {
namespace {

// The texels of a block by channel, in the order of the format: column by column.
struct Texels {
    uint8x16_t c[4]; // red, green, blue, alpha
};

/**
 * @brief  Loads two blocks that are next to each other
 * @param  in      8 x 4 RGBA8 texels
 * @param  stride  bytes from one row to the next
 * @param  t       receives the left and the right block
 * @return nothing
 */
inline void load(const uint8_t* in, size_t stride, Texels t[2]) {
    const uint8x8x4_t r0 = vld4_u8(in), r1 = vld4_u8(in + stride), r2 = vld4_u8(in + 2 * stride),
                      r3 = vld4_u8(in + 3 * stride);
    for (int c = 0; c < 4; c++) {
        const uint8x8x2_t a = vtrn_u8(r0.val[c], r1.val[c]), b = vtrn_u8(r2.val[c], r3.val[c]);
        // one column of each block per register
        const uint16x4x2_t even =
                vtrn_u16(vreinterpret_u16_u8(a.val[0]), vreinterpret_u16_u8(b.val[0]));
        const uint16x4x2_t odd =
                vtrn_u16(vreinterpret_u16_u8(a.val[1]), vreinterpret_u16_u8(b.val[1]));
        const uint32x2x2_t left =
                vtrn_u32(vreinterpret_u32_u16(even.val[0]), vreinterpret_u32_u16(odd.val[0]));
        const uint32x2x2_t right =
                vtrn_u32(vreinterpret_u32_u16(even.val[1]), vreinterpret_u32_u16(odd.val[1]));
        t[0].c[c] = vreinterpretq_u8_u32(vcombine_u32(left.val[0], right.val[0]));
        t[1].c[c] = vreinterpretq_u8_u32(vcombine_u32(left.val[1], right.val[1]));
    }
}

/** @brief Adds up a vector. @param v values @return the sum */
inline uint32_t sum(uint32x4_t v) {
    const uint32x2_t s = vadd_u32(vget_low_u32(v), vget_high_u32(v));
    return vget_lane_u32(vpadd_u32(s, s), 0);
}

/** @brief Writes a number with the highest byte first. @param p target @param v number @return
 * nothing */
inline void put32(uint8_t* p, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(p, &v, 4);
}

// ------------------------------------------------------------------------------------- colours

// The brightness steps of the eight tables, times 3: they are compared with the sum of 3 channels.
constexpr uint16_t kStep[8][2] = {{6, 24},   {15, 51},  {27, 87},  {39, 126},
                                  {54, 180}, {72, 240}, {99, 318}, {141, 549}};

// The tables worth trying: those with a large step near the largest distance from the base colour,
// and some with a small step near it, for texels that all have the same distance.
constexpr uint8_t kCandidates[8][4] = {{0, 1, 2, 3}, {0, 1, 2, 4}, {1, 2, 4, 5}, {1, 2, 5, 6},
                                       {2, 3, 6, 7}, {2, 3, 4, 7}, {3, 4, 5, 6}, {4, 5, 6, 7}};
// Which of these four belong to a distance, by the distance / 8
constexpr uint8_t kCandidatesFor[36] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4,
                                        4, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7};

/**
 * @brief  Squared error of half a block with one of the tables
 * @param  d  distances from the base colour (sum of the channels, without sign)
 * @param  t  table
 * @return four parts of the sum
 */
inline uint32x4_t tableError(uint16x8_t d, int t) {
    const uint16x8_t m = vminq_u16(vabdq_u16(d, vld1q_dup_u16(&kStep[t][0])),
                                   vabdq_u16(d, vld1q_dup_u16(&kStep[t][1])));
    return vmlal_u16(vmull_u16(vget_low_u16(m), vget_low_u16(m)), vget_high_u16(m),
                     vget_high_u16(m));
}

/**
 * @brief  Finds the table with the best brightness steps for half a block
 * @param  d      distances from the base colour (sum of the channels, without sign)
 * @param  most   the largest one
 * @param  error  the squared error is added to this
 * @return number of the table
 */
inline int bestTable(uint16x8_t d, unsigned most, uint32_t* error) {
    if (most <= 10) { // no other table has such small steps
        *error += sum(tableError(d, 0));
        return 0;
    }
    const uint8_t* c = kCandidates[kCandidatesFor[std::min(most >> 3, 35u)]];
    uint32x2_t part[4];
    for (int i = 0; i < 4; i++) {
        const uint32x4_t e = tableError(d, c[i]);
        part[i] = vadd_u32(vget_low_u32(e), vget_high_u32(e));
    }
    uint32_t v[4];
    vst1q_u32(v, vcombine_u32(vpadd_u32(part[0], part[1]), vpadd_u32(part[2], part[3])));
    int best = 0;
    for (int i = 1; i < 4; i++) {
        if (v[i] < v[best]) best = i;
    }
    *error += v[best];
    return c[best];
}

/**
 * @brief  Writes a block as a plane: the colours at three corners, everything else is interpolated
 * @param  corner  colours times 80 at (0,0), (4,0) and (0,4), by corner and channel
 * @param  out     receives 8 bytes
 * @return nothing
 */
void putPlane(const int corner[3][3], uint8_t* out) {
    unsigned q[3][3]; // red and blue have 6 bits, green 7
    for (int i = 0; i < 3; i++) {
        for (int c = 0; c < 3; c++) {
            const unsigned v = std::min(std::max(corner[i][c], 0), 80 * 255);
            q[i][c] = (v * (c == 1 ? 127 : 63) + 40 * 255) / (80 * 255);
        }
    }
    const unsigned ro = q[0][0], go = q[0][1], bo = q[0][2];
    // The mode is marked by a difference of blue that leads out of the range 0..31, and red and
    // green must not do that. Bits without a meaning of their own see to it.
    auto signed3 = [](unsigned v) { return static_cast<int>(v & 3) - static_cast<int>(v & 4); };
    const unsigned r = static_cast<int>(ro >> 2) + signed3((ro & 3) << 1 | go >> 6) < 0;
    const unsigned g = static_cast<int>(go >> 2 & 15) + signed3((go & 3) << 1 | bo >> 5) < 0;
    const bool up = (bo >> 3 & 3) + (bo >> 1 & 3) > 3;
    put32(out,
          r << 31 | ro << 25 | (go >> 6) << 24 | g << 23 | (go & 63) << 17 | (bo >> 5) << 16 |
                  (up ? 7u : 0u) << 13 | (bo >> 3 & 3) << 11 | (up ? 0u : 1u) << 10 |
                  (bo & 7) << 7 | (q[1][0] >> 1) << 2 | 2 | (q[1][0] & 1));
    put32(out + 4, q[1][1] << 25 | q[1][2] << 19 | q[2][0] << 13 | q[2][1] << 6 | q[2][2]);
}

/**
 * @brief  Encodes the colours of a block
 * @param  t    texels
 * @param  out  receives 8 bytes
 * @return nothing
 */
void encodeColor(const Texels& t, uint8_t* out) {
    // Sums of the rows, the columns and the squares
    uint16_t rows[3][4], cols[3][4];
    uint32x4_t squares = vdupq_n_u32(0);
    for (int c = 0; c < 3; c++) {
        const uint8x8_t lo = vget_low_u8(t.c[c]), hi = vget_high_u8(t.c[c]);
        const uint16x8_t s = vaddl_u8(lo, hi);
        vst1_u16(rows[c], vadd_u16(vget_low_u16(s), vget_high_u16(s)));
        vst1_u16(cols[c], vmovn_u32(vpaddlq_u16(vpaddlq_u8(t.c[c]))));
        squares = vpadalq_u16(squares, vmull_u8(lo, lo));
        squares = vpadalq_u16(squares, vmull_u8(hi, hi));
    }

    // Two halves, side by side or one above the other: the way in which they differ more.
    int half[2][3], total[3], sideways = 0, upright = 0;
    for (int c = 0; c < 3; c++) {
        const int left = cols[c][0] + cols[c][1], top = rows[c][0] + rows[c][1];
        total[c] = left + cols[c][2] + cols[c][3];
        const int dh = 2 * left - total[c], dv = 2 * top - total[c];
        sideways += dh * dh;
        upright += dv * dv;
    }
    const bool stacked = upright > sideways;
    for (int c = 0; c < 3; c++) {
        half[0][c] = stacked ? rows[c][0] + rows[c][1] : cols[c][0] + cols[c][1];
        half[1][c] = total[c] - half[0][c];
    }

    // Their base colours: with 5 bits if the second one is near enough to the first, else with 4
    int base[2][3];
    uint32_t head = 0;
    bool near = true;
    for (int c = 0; c < 3; c++) {
        const int a = (((half[0][c] + 4) >> 3) * 249 + 1014) >> 11,
                  b = (((half[1][c] + 4) >> 3) * 249 + 1014) >> 11;
        near &= b - a >= -4 && b - a <= 3;
        base[0][c] = a << 3 | a >> 2;
        base[1][c] = b << 3 | b >> 2;
        head |= static_cast<uint32_t>(a << 3 | ((b - a) & 7)) << (24 - 8 * c);
    }
    if (!near) {
        head = 0;
        for (int c = 0; c < 3; c++) {
            const int a = (((half[0][c] + 4) >> 3) * 15 + 135) >> 8,
                      b = (((half[1][c] + 4) >> 3) * 15 + 135) >> 8;
            base[0][c] = a * 17;
            base[1][c] = b * 17;
            head |= static_cast<uint32_t>(a << 4 | b) << (24 - 8 * c);
        }
    }

    // The steps change all channels by the same amount, so only the sum of the channels counts.
    const uint16_t s0 = base[0][0] + base[0][1] + base[0][2],
                   s1 = base[1][0] + base[1][1] + base[1][2];
    auto spread = [&](uint16_t first, uint16_t second,
                      uint16x8_t v[2]) { // a value per half -> per texel
        if (stacked) {
            const uint32_t pair = first | first << 16, other = second | second << 16;
            v[0] = v[1] =
                    vreinterpretq_u16_u64(vdupq_n_u64(static_cast<uint64_t>(other) << 32 | pair));
        } else {
            v[0] = vdupq_n_u16(first);
            v[1] = vdupq_n_u16(second);
        }
    };
    uint16x8_t b[2], d[2];
    int16x8_t diff[2];
    spread(s0, s1, b);
    diff[0] = vreinterpretq_s16_u16(
            vsubq_u16(vaddw_u8(vaddl_u8(vget_low_u8(t.c[0]), vget_low_u8(t.c[1])),
                               vget_low_u8(t.c[2])),
                      b[0]));
    diff[1] = vreinterpretq_s16_u16(
            vsubq_u16(vaddw_u8(vaddl_u8(vget_high_u8(t.c[0]), vget_high_u8(t.c[1])),
                               vget_high_u8(t.c[2])),
                      b[1]));
    d[0] = vreinterpretq_u16_s16(vabsq_s16(diff[0]));
    d[1] = vreinterpretq_u16_s16(vabsq_s16(diff[1]));

    uint32_t error = 0;
    uint16x8_t part[2] = {d[0], d[1]}; // the halves
    if (stacked) {
        const uint32x4x2_t h = vuzpq_u32(vreinterpretq_u32_u16(d[0]), vreinterpretq_u32_u16(d[1]));
        part[0] = vreinterpretq_u16_u32(h.val[0]);
        part[1] = vreinterpretq_u16_u32(h.val[1]);
    }
    uint16x4_t most = vpmax_u16(vmax_u16(vget_low_u16(part[0]), vget_high_u16(part[0])),
                                vmax_u16(vget_low_u16(part[1]), vget_high_u16(part[1])));
    most = vpmax_u16(most, most);
    const uint32_t largest = vget_lane_u32(vreinterpret_u32_u16(most), 0);
    const int table[2] = {bestTable(part[0], largest & 0xffff, &error),
                          bestTable(part[1], largest >> 16, &error)};

    // Would a plane be better? Compare the sums of the squared errors of all channels.
    uint32x4_t dd = vmull_u16(vget_low_u16(d[0]), vget_low_u16(d[0]));
    dd = vmlal_u16(dd, vget_high_u16(d[0]), vget_high_u16(d[0]));
    dd = vmlal_u16(dd, vget_low_u16(d[1]), vget_low_u16(d[1]));
    dd = vmlal_u16(dd, vget_high_u16(d[1]), vget_high_u16(d[1]));
    static constexpr int kRounding = 48; // of the plane's corners
    const int all = sum(squares);
    int halves = all + (static_cast<int>(error) - static_cast<int>(sum(dd))) / 3;
    for (int c = 0; c < 3; c++) {
        halves += 8 * (base[0][c] * base[0][c] + base[1][c] * base[1][c]) -
                2 * (base[0][c] * half[0][c] + base[1][c] * half[1][c]);
    }
    if (halves > kRounding) {
        int plane = 0, slope[3][2];
        for (int c = 0; c < 3; c++) {
            const int x = 3 * (cols[c][3] - cols[c][0]) + cols[c][2] - cols[c][1];
            const int y = 3 * (rows[c][3] - rows[c][0]) + rows[c][2] - rows[c][1];
            plane += 5 * total[c] * total[c] + x * x + y * y;
            slope[c][0] = x;
            slope[c][1] = y;
        }
        if (all - plane / 80 + kRounding < halves) {
            int corner[3][3];
            for (int c = 0; c < 3; c++) {
                corner[0][c] = 5 * total[c] - 3 * (slope[c][0] + slope[c][1]);
                corner[1][c] = corner[0][c] + 8 * slope[c][0];
                corner[2][c] = corner[0][c] + 8 * slope[c][1];
            }
            putPlane(corner, out);
            return;
        }
    }

    // Two bits per texel: darker than the base colour, and the large step
    uint16x8_t limit[2];
    spread((kStep[table[0]][0] + kStep[table[0]][1]) / 2,
           (kStep[table[1]][0] + kStep[table[1]][1]) / 2, limit);
    static constexpr uint8_t kBit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x8_t bit = vld1_u8(kBit);
    const uint8x8_t l0 = vand_u8(vmovn_u16(vcgtq_u16(d[0], limit[0])), bit);
    const uint8x8_t l1 = vand_u8(vmovn_u16(vcgtq_u16(d[1], limit[1])), bit);
    const uint8x8_t m0 = vand_u8(vmovn_u16(vcltq_s16(diff[0], vdupq_n_s16(0))), bit);
    const uint8x8_t m1 = vand_u8(vmovn_u16(vcltq_s16(diff[1], vdupq_n_s16(0))), bit);
    const uint8x8_t p = vpadd_u8(vpadd_u8(l0, l1), vpadd_u8(m0, m1));
    const uint32_t bits = vget_lane_u32(vreinterpret_u32_u8(vpadd_u8(p, p)), 0);
    put32(out, head | table[0] << 5 | table[1] << 2 | (near ? 2 : 0) | (stacked ? 1 : 0));
    put32(out + 4, bits);
}

// --------------------------------------------------------------------------------------- alpha

constexpr int8_t kAlphaStep[16][8] =
        {{-3, -6, -9, -15, 2, 5, 8, 14}, {-3, -7, -10, -13, 2, 6, 9, 12},
         {-2, -5, -8, -13, 1, 4, 7, 12}, {-2, -4, -6, -13, 1, 3, 5, 12},
         {-3, -6, -8, -12, 2, 5, 7, 11}, {-3, -7, -9, -11, 2, 6, 8, 10},
         {-4, -7, -8, -11, 3, 6, 7, 10}, {-3, -5, -8, -11, 2, 4, 7, 10},
         {-2, -6, -8, -10, 1, 5, 7, 9},  {-2, -5, -8, -10, 1, 4, 7, 9},
         {-2, -4, -8, -10, 1, 3, 7, 9},  {-2, -5, -7, -10, 1, 4, 6, 9},
         {-3, -4, -7, -10, 2, 3, 6, 9},  {-1, -2, -3, -10, 0, 1, 2, 9},
         {-4, -6, -8, -9, 3, 5, 7, 8},   {-3, -5, -7, -9, 2, 4, 6, 8}};
// The tables that are tried
constexpr uint8_t kAlphaTables[8] = {0, 2, 3, 5, 8, 10, 13, 15};

/**
 * @brief  Encodes the alpha values of a block
 * @param  a    the values
 * @param  out  receives 8 bytes
 * @return nothing
 */
void encodeAlpha(uint8x16_t a, uint8_t* out) {
    uint8x8_t lo = vpmin_u8(vget_low_u8(a), vget_high_u8(a)),
              hi = vpmax_u8(vget_low_u8(a), vget_high_u8(a));
    for (int i = 0; i < 3; i++) {
        lo = vpmin_u8(lo, lo);
        hi = vpmax_u8(hi, hi);
    }
    const int least = vget_lane_u8(lo, 0), most = vget_lane_u8(hi, 0);

    if (least == most) { // table 13 has the step 0
        out[0] = least;
        out[1] = 1 << 4 | 13;
        memcpy(out + 2, "\x92\x49\x24\x92\x49\x24", 6);
        return;
    }
    uint32_t bestError = ~0u;
    int bestTable = 0, bestFactor = 1, bestBase = 0;
    for (const int i : kAlphaTables) {
        const int8_t* s = kAlphaStep[i];
        const int span = s[7] - s[3], range = most - least;
        const int factor = std::min(std::max((range + span / 2) / span, 1), 15);
        const int base =
                std::min(std::max((least + most - (s[3] + s[7]) * factor + 1) >> 1, 0), 255);
        uint8x16_t d = vdupq_n_u8(255);
        for (int k = 0; k < 8; k++) {
            const int v = std::min(std::max(base + s[k] * factor, 0), 255);
            d = vminq_u8(d, vabdq_u8(a, vdupq_n_u8(v)));
        }
        uint32x4_t e = vpaddlq_u16(vmull_u8(vget_low_u8(d), vget_low_u8(d)));
        e = vpadalq_u16(e, vmull_u8(vget_high_u8(d), vget_high_u8(d)));
        const uint32_t error = sum(e);
        if (error < bestError) {
            bestError = error;
            bestTable = i;
            bestFactor = factor;
            bestBase = base;
            if (!error) break;
        }
    }
    uint8x16_t d = vdupq_n_u8(255), index = vdupq_n_u8(0);
    for (int k = 0; k < 8; k++) {
        const int v = std::min(std::max(bestBase + kAlphaStep[bestTable][k] * bestFactor, 0), 255);
        const uint8x16_t e = vabdq_u8(a, vdupq_n_u8(v)), better = vcltq_u8(e, d);
        index = vbslq_u8(better, vdupq_n_u8(k), index);
        d = vminq_u8(d, e);
    }
    uint8_t n[16];
    vst1q_u8(n, index);
    uint64_t bits = 0;
    for (const uint8_t v : n) bits = bits << 3 | v;
    out[0] = bestBase;
    out[1] = bestFactor << 4 | bestTable;
    for (int i = 0; i < 6; i++) out[2 + i] = bits >> (40 - 8 * i);
}

} // namespace

void etc2EncodeRow(const uint8_t* in, size_t stride, int blocks, uint8_t* out) {
    for (int i = 0; i < blocks; i += 2, in += 32) {
        Texels t[2];
        load(in, stride, t);
        for (int k = 0; k < 2 && i + k < blocks; k++, out += 16) {
            encodeAlpha(t[k].c[3], out);
            encodeColor(t[k], out + 8);
        }
    }
}

} // namespace gles
} // namespace android

#endif // __ARM_NEON
