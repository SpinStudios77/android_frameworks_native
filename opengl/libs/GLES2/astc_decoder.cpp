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

// The names and numbers follow the ASTC chapter of the Khronos Data Format Specification.

#include "astc_decoder.h"

#if defined(__ARM_NEON)

#include <arm_neon.h>
#include <string.h>

#include <algorithm>
#include <mutex>

namespace android {
namespace gles {

// ---------------------------------------------------------------- value ranges and their tables

namespace {

// A range of stored integers: value = (trit or quint) * 2^bits + bits.
struct Range {
    uint8_t trits, quints; // 1 if the range uses them
    uint8_t bits;
};

constexpr int kWeightRanges = 12;
constexpr Range kWeightRange[kWeightRanges] = {
        {0, 0, 1}, {1, 0, 0}, {0, 0, 2}, {0, 1, 0}, {1, 0, 1}, {0, 0, 3}, // 2, 3, 4, 5, 6, 8 values
        {0, 1, 1}, {1, 0, 2}, {0, 0, 4}, {0, 1, 2}, {1, 0, 3}, {0, 0, 5}, // 10, 12, 16, 20, 24, 32
};

constexpr int kColorRanges = 17;
constexpr Range kColorRange[kColorRanges] = {
        {1, 0, 1}, {0, 0, 3}, {0, 1, 1}, {1, 0, 2}, {0, 0, 4},
        {0, 1, 2}, // 6, 8, 10, 12, 16, 20 values
        {1, 0, 3}, {0, 0, 5}, {0, 1, 3}, {1, 0, 4}, {0, 0, 6},
        {0, 1, 4},                                             // 24, 32, 40, 48, 64, 80
        {1, 0, 5}, {0, 0, 7}, {0, 1, 5}, {1, 0, 6}, {0, 0, 8}, // 96, 128, 160, 192, 256
};

/**
 * @brief  Size of a sequence of integers
 * @param  r  their range
 * @param  n  number of integers
 * @return size in bits
 */
constexpr int sequenceBits(const Range& r, int n) {
    return (n * 8 * r.trits + 4) / 5 + (n * 7 * r.quints + 2) / 3 + n * r.bits;
}

} // namespace

struct AstcTables {
    uint8_t weight[kWeightRanges][32]; // stored value -> 0..64
    uint8_t color[kColorRanges][256];  // stored value -> 0..255
    uint16_t trits[256];               // 8 bits -> five trits, 2 bits each
    uint16_t quints[128];              // 7 bits -> three quints, 3 bits each
    // Range of the colour values by half their number and the space there is; 255 = invalid.
    uint8_t colorRange[10][128];

    AstcTables();
};

namespace {

/**
 * @brief  Repeats a bit pattern until the result is filled
 * @param  v     pattern
 * @param  bits  its size
 * @param  to    size of the result in bits
 * @return the result
 */
constexpr unsigned replicate(unsigned v, int bits, int to) {
    unsigned r = 0;
    for (int shift = to - bits; shift > -bits; shift -= bits)
        r |= shift >= 0 ? v << shift : v >> -shift;
    return r;
}

} // namespace

/** @brief Fills the tables. */
AstcTables::AstcTables() {
    for (int i = 0; i < kWeightRanges; i++) {
        const Range& r = kWeightRange[i];
        for (int v = 0; v < 32; v++) {
            const unsigned low = v & ((1 << r.bits) - 1), d = v >> r.bits, b = low >> 1;
            unsigned w;
            if (!r.trits && !r.quints) {
                w = replicate(low, r.bits, 6);
            } else if (!r.bits) {
                w = d * (r.trits ? 32 : 16);
                if (w > 32) w--; // undone below
            } else {
                static constexpr uint8_t kTritC[4] = {0, 50, 23, 11}, kQuintC[3] = {0, 28, 13};
                const unsigned a = v & 1 ? 0x7f : 0;
                unsigned m = 0;
                if (r.trits && r.bits == 2) m = b * 0x45;   // b000b0b
                if (r.trits && r.bits == 3) m = b << 5 | b; // cb000cb
                if (r.quints && r.bits == 2) m = b * 0x42;  // b0000b0
                unsigned t = d * (r.trits ? kTritC[r.bits] : kQuintC[r.bits]) + m;
                t ^= a;
                w = (a & 0x20) | (t >> 2);
            }
            weight[i][v] = w > 32 ? w + 1 : w;
        }
    }
    for (int i = 0; i < kColorRanges; i++) {
        const Range& r = kColorRange[i];
        for (int v = 0; v < 256; v++) {
            const unsigned low = v & ((1 << r.bits) - 1), d = v >> r.bits, b = low >> 1;
            if (!r.trits && !r.quints) {
                color[i][v] = replicate(low, r.bits, 8);
                continue;
            }
            static constexpr uint8_t kTritC[7] = {0, 204, 93, 44, 22, 11, 5},
                                     kQuintC[6] = {0, 113, 54, 26, 13, 6};
            const unsigned a = v & 1 ? 0x1ff : 0;
            unsigned m = 0;
            if (r.trits) {
                switch (r.bits) {
                    case 2:
                        m = b * 0x116;
                        break; // b000b0bb0
                    case 3:
                        m = b << 7 | b << 2 | b;
                        break; // cb000cbcb
                    case 4:
                        m = b << 6 | b;
                        break; // dcb000dcb
                    case 5:
                        m = b << 5 | b >> 2;
                        break; // edcb000ed
                    case 6:
                        m = b << 4 | b >> 4;
                        break; // fedcb000f
                }
            } else {
                switch (r.bits) {
                    case 2:
                        m = b * 0x10c;
                        break; // b0000bb00
                    case 3:
                        m = b << 7 | b << 1 | b >> 1;
                        break; // cb0000cbc
                    case 4:
                        m = b << 6 | b >> 1;
                        break; // dcb0000dc
                    case 5:
                        m = b << 5 | b >> 3;
                        break; // edcb0000e
                }
            }
            unsigned t = d * (r.trits ? kTritC[r.bits] : kQuintC[r.bits]) + m;
            t ^= a;
            color[i][v] = (a & 0x80) | (t >> 2);
        }
    }
    for (unsigned t = 0; t < 256; t++) {
        unsigned c, t0, t1, t2, t3, t4;
        if ((t >> 2 & 7) == 7) {
            c = (t >> 5 & 7) << 2 | (t & 3);
            t4 = t3 = 2;
        } else {
            c = t & 31;
            if ((t >> 5 & 3) == 3) {
                t4 = 2;
                t3 = t >> 7;
            } else {
                t4 = t >> 7;
                t3 = t >> 5 & 3;
            }
        }
        if ((c & 3) == 3) {
            t2 = 2;
            t1 = c >> 4;
            t0 = (c >> 3 & 1) << 1 | (c >> 2 & ~(c >> 3) & 1);
        } else if ((c >> 2 & 3) == 3) {
            t2 = t1 = 2;
            t0 = c & 3;
        } else {
            t2 = c >> 4;
            t1 = c >> 2 & 3;
            t0 = (c >> 1 & 1) << 1 | (c & ~(c >> 1) & 1);
        }
        trits[t] = t0 | t1 << 2 | t2 << 4 | t3 << 6 | t4 << 8;
    }
    for (unsigned q = 0; q < 128; q++) {
        unsigned c, q0, q1, q2;
        if ((q >> 1 & 3) == 3 && !(q >> 5 & 3)) {
            q2 = (q & 1) << 2 | (q >> 4 & ~q & 1) << 1 | (q >> 3 & ~q & 1);
            q1 = q0 = 4;
        } else {
            if ((q >> 1 & 3) == 3) {
                q2 = 4;
                c = (q >> 3 & 3) << 3 | (~(q >> 5) & 3) << 1 | (q & 1);
            } else {
                q2 = q >> 5 & 3;
                c = q & 31;
            }
            if ((c & 7) == 5) {
                q1 = 4;
                q0 = c >> 3;
            } else {
                q1 = c >> 3;
                q0 = c & 7;
            }
        }
        quints[q] = q0 | q1 << 3 | q2 << 6;
    }
    memset(colorRange, 255, sizeof(colorRange));
    for (int pairs = 1; pairs <= 9; pairs++) {
        for (int space = 0; space < 128; space++) {
            if (space < (13 * pairs * 2 + 4) / 5) continue;
            for (int i = 0; i < kColorRanges; i++) {
                if (sequenceBits(kColorRange[i], pairs * 2) <= space) colorRange[pairs][space] = i;
            }
        }
    }
}

namespace {

/** @brief The common tables. @return them, filled */
const AstcTables& tables() {
    static const AstcTables t;
    return t;
}

// ------------------------------------------------------------------------------ reading blocks

/**
 * @brief  Reads bits
 * @param  p    data, with at least 4 readable bytes behind the last bit
 * @param  pos  number of the first bit
 * @return that bit and the following ones; the lowest 25 are right
 */
inline uint32_t bitsAt(const uint8_t* p, unsigned pos) {
    uint32_t v;
    memcpy(&v, p + (pos >> 3), 4);
    return v >> (pos & 7);
}

/**
 * @brief  Reads a sequence of integers and translates them
 * @param  p      data, see bitsAt()
 * @param  pos    number of the first bit
 * @param  n      number of integers
 * @param  r      their range
 * @param  table  translation of a stored value
 * @param  t      common tables
 * @param  out    receives the results; up to 4 more bytes may be written
 * @return nothing
 */
inline void readSequence(const uint8_t* p, unsigned pos, int n, const Range& r,
                         const uint8_t* table, const AstcTables& t, uint8_t* out) {
    const unsigned b = r.bits, mask = (1u << b) - 1;
    if (r.trits) {
        for (; n >= 5; n -= 5, out += 5) {
            const uint32_t v = bitsAt(p, pos);
            pos += 3 * b + 5;
            const uint32_t w = bitsAt(p, pos);
            pos += 2 * b + 3;
            const unsigned packed = (v >> b & 3) | (v >> (2 * b + 2) & 3) << 2 |
                    (v >> (3 * b + 4) & 1) << 4 | (w >> b & 3) << 5 | (w >> (2 * b + 2) & 1) << 7;
            const unsigned d = t.trits[packed];
            out[0] = table[(d & 3) << b | (v & mask)];
            out[1] = table[(d >> 2 & 3) << b | (v >> (b + 2) & mask)];
            out[2] = table[(d >> 4 & 3) << b | (v >> (2 * b + 4) & mask)];
            out[3] = table[(d >> 6 & 3) << b | (w & mask)];
            out[4] = table[(d >> 8) << b | (w >> (b + 2) & mask)];
        }
        if (n > 0) { // an incomplete group: the missing bits count as 0
            static constexpr uint8_t kSize[5] = {2, 2, 1, 2, 1}, kShift[5] = {0, 2, 4, 5, 7};
            unsigned packed = 0, low[5];
            for (int i = 0; i < n; i++) {
                const uint32_t v = bitsAt(p, pos);
                low[i] = v & mask;
                packed |= (v >> b & ((1 << kSize[i]) - 1)) << kShift[i];
                pos += b + kSize[i];
            }
            const unsigned d = t.trits[packed];
            for (int i = 0; i < n; i++) out[i] = table[(d >> (2 * i) & 3) << b | low[i]];
        }
    } else if (r.quints) {
        for (; n >= 3; n -= 3, out += 3) {
            const uint32_t v = bitsAt(p, pos);
            pos += 3 * b + 7;
            const unsigned packed =
                    (v >> b & 7) | (v >> (2 * b + 3) & 3) << 3 | (v >> (3 * b + 5) & 3) << 5;
            const unsigned d = t.quints[packed];
            out[0] = table[(d & 7) << b | (v & mask)];
            out[1] = table[(d >> 3 & 7) << b | (v >> (b + 3) & mask)];
            out[2] = table[(d >> 6) << b | (v >> (2 * b + 5) & mask)];
        }
        if (n > 0) {
            static constexpr uint8_t kSize[3] = {3, 2, 2}, kShift[3] = {0, 3, 5};
            unsigned packed = 0, low[3];
            for (int i = 0; i < n; i++) {
                const uint32_t v = bitsAt(p, pos);
                low[i] = v & mask;
                packed |= (v >> b & ((1 << kSize[i]) - 1)) << kShift[i];
                pos += b + kSize[i];
            }
            const unsigned d = t.quints[packed];
            for (int i = 0; i < n; i++) out[i] = table[(d >> (3 * i) & 7) << b | low[i]];
        }
    } else {
        for (; n > 0; n -= 3, out += 3) {
            const uint32_t v = bitsAt(p, pos);
            pos += 3 * b;
            out[0] = table[v & mask];
            out[1] = table[v >> b & mask];
            out[2] = table[v >> (2 * b) & mask];
        }
    }
}

// ------------------------------------------------------------------------------------- colours

// The two colours of each partition: [end][channel][partition], padded for table lookups.
struct Endpoints {
    uint8_t v[2][4][8];

    /** @brief Stores a colour. @param e end @param p partition @param r,g,b,a channels @return
     * nothing */
    void set(int e, int p, int r, int g, int b, int a) {
        v[e][0][p] = r;
        v[e][1][p] = g;
        v[e][2][p] = b;
        v[e][3][p] = a;
    }
    /** @brief Stores a colour, limited to 0..255. @param as set() @return nothing */
    void setClamped(int e, int p, int r, int g, int b, int a) {
        auto c = [](int x) { return x < 0 ? 0 : x > 255 ? 255 : x; };
        set(e, p, c(r), c(g), c(b), c(a));
    }
};

/** @brief "bit_transfer_signed" of the specification. @param a becomes the offset @param b the base
 * @return nothing */
inline void bitTransferSigned(int& a, int& b) {
    b = b >> 1 | (a & 0x80);
    a = a >> 1 & 0x3f;
    if (a & 0x20) a -= 0x40;
}

/**
 * @brief  Computes the two colours of a partition
 * @param  mode  colour endpoint mode
 * @param  v     its values, 0..255
 * @param  p     partition
 * @param  e     receives the colours
 * @return nothing. HDR modes give magenta.
 */
void decodeEndpoints(int mode, const uint8_t* v, int p, Endpoints& e) {
    int v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3], v4 = v[4], v5 = v[5], v6 = v[6], v7 = v[7];
    switch (mode) {
        case 0: // luminance
            e.set(0, p, v0, v0, v0, 255);
            e.set(1, p, v1, v1, v1, 255);
            break;
        case 1: { // luminance, base and offset
            const int l0 = v0 >> 2 | (v1 & 0xc0), l1 = std::min(l0 + (v1 & 0x3f), 255);
            e.set(0, p, l0, l0, l0, 255);
            e.set(1, p, l1, l1, l1, 255);
            break;
        }
        case 4: // luminance and alpha
            e.set(0, p, v0, v0, v0, v2);
            e.set(1, p, v1, v1, v1, v3);
            break;
        case 5: // luminance and alpha, base and offset
            bitTransferSigned(v1, v0);
            bitTransferSigned(v3, v2);
            e.set(0, p, v0, v0, v0, v2);
            e.setClamped(1, p, v0 + v1, v0 + v1, v0 + v1, v2 + v3);
            break;
        case 6: // RGB, base and scale
            e.set(0, p, v0 * v3 >> 8, v1 * v3 >> 8, v2 * v3 >> 8, 255);
            e.set(1, p, v0, v1, v2, 255);
            break;
        case 10: // RGB, base and scale, and two alphas
            e.set(0, p, v0 * v3 >> 8, v1 * v3 >> 8, v2 * v3 >> 8, v4);
            e.set(1, p, v0, v1, v2, v5);
            break;
        case 8: // RGB
            v6 = v7 = 255;
            [[fallthrough]];
        case 12: // RGBA
            if (v1 + v3 + v5 >= v0 + v2 + v4) {
                e.set(0, p, v0, v2, v4, v6);
                e.set(1, p, v1, v3, v5, v7);
            } else {
                e.set(0, p, (v1 + v5) >> 1, (v3 + v5) >> 1, v5, v7);
                e.set(1, p, (v0 + v4) >> 1, (v2 + v4) >> 1, v4, v6);
            }
            break;
        case 9:  // RGB, base and offset
        case 13: // RGBA, base and offset
            bitTransferSigned(v1, v0);
            bitTransferSigned(v3, v2);
            bitTransferSigned(v5, v4);
            if (mode == 13) {
                bitTransferSigned(v7, v6);
            } else {
                v6 = 255;
                v7 = 0;
            }
            if (v1 + v3 + v5 >= 0) {
                e.set(0, p, v0, v2, v4, v6);
                e.setClamped(1, p, v0 + v1, v2 + v3, v4 + v5, v6 + v7);
            } else {
                e.setClamped(0, p, (v0 + v1 + v4 + v5) >> 1, (v2 + v3 + v4 + v5) >> 1, v4 + v5,
                             v6 + v7);
                e.set(1, p, (v0 + v4) >> 1, (v2 + v4) >> 1, v4, v6);
            }
            break;
        default:
            e.set(0, p, 255, 0, 255, 255);
            e.set(1, p, 255, 0, 255, 255);
            break;
    }
}

// ---------------------------------------------------------------------------------- partitions

// Decides which partition a texel belongs to: four planes over the block, the highest one wins.
struct Partitions {
    uint8_t dx[4], dy[4], start[4];

    /**
     * @brief  Prepares a pattern
     * @param  seed   partition index of the block
     * @param  count  number of partitions, 2 to 4
     * @param  small  whether the block has less than 31 texels
     */
    Partitions(unsigned seed, int count, bool small) {
        seed += (count - 1) * 1024;
        uint32_t p = seed;
        p ^= p >> 15;
        p -= p << 17;
        p += p << 7;
        p += p << 4;
        p ^= p >> 5;
        p += p << 16;
        p ^= p >> 7;
        p ^= p >> 3;
        p ^= p << 6;
        p ^= p >> 17;
        int sh1 = seed & 2 ? 4 : 5, sh2 = count == 3 ? 6 : 5;
        if (!(seed & 1)) std::swap(sh1, sh2);
        for (int i = 0; i < 4; i++) {
            const unsigned x = p >> (8 * i) & 15, y = p >> (8 * i + 4) & 15;
            dx[i] = x * x >> sh1;
            dy[i] = y * y >> sh2;
            if (small) {
                dx[i] *= 2;
                dy[i] *= 2;
            }
            start[i] = p >> (14 - 4 * i);
        }
        used = count;
    }

    /**
     * @brief  The partitions of eight texels
     * @param  x  first texel's column
     * @param  y  row
     * @return partition numbers
     */
    uint8x8_t at(int x, int y) const {
        static constexpr uint8_t kStep[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const uint8x8_t step = vadd_u8(vld1_u8(kStep), vdup_n_u8(x)), mask = vdup_n_u8(63);
        auto plane = [&](int i) {
            return vand_u8(vmla_u8(vdup_n_u8(start[i] + dy[i] * y), step, vdup_n_u8(dx[i])), mask);
        };
        const uint8x8_t a = plane(0), b = plane(1);
        const uint8x8_t c = used > 2 ? plane(2) : vdup_n_u8(0),
                        d = used > 3 ? plane(3) : vdup_n_u8(0);
        // the first of the highest planes
        const uint8x8_t cd = vmax_u8(c, d), bcd = vmax_u8(b, cd);
        const uint8x8_t last = vbsl_u8(vcge_u8(c, d), vdup_n_u8(2), vdup_n_u8(3));
        const uint8x8_t rest = vbsl_u8(vcge_u8(b, cd), vdup_n_u8(1), last);
        return vbic_u8(rest, vcge_u8(a, bcd));
    }

    int used;
};

/**
 * @brief  Mixes a channel of eight texels
 * @param  a,b   the two ends
 * @param  w     weights 0..64 of b
 * @param  srgb  rounding of sRGB formats
 * @return the values
 */
inline uint8x8_t mix(uint8x8_t a, uint8x8_t b, uint8x8_t w, bool srgb) {
    const uint16x8_t s = vmlal_u8(vmull_u8(a, vsub_u8(vdup_n_u8(64), w)), b, w);
    if (srgb) return vrshrn_n_u16(s, 6);
    // (257 * s + 32) >> 14: the ends are extended to 16 bits, the upper 8 of the result are kept
    return vshrn_n_u16(vaddq_u16(s, vshrq_n_u16(vaddq_u16(s, vdupq_n_u16(32)), 8)), 6);
}

} // namespace

// ------------------------------------------------------------------------------------- decoder

AstcDecoder::AstcDecoder(int blockWidth, int blockHeight, bool srgb)
      : mTables(tables()),
        mBlockWidth(blockWidth),
        mBlockHeight(blockHeight),
        mChunks((blockWidth + 7) / 8),
        mSrgb(srgb) {
    for (int i = 0; i < 2048; i++) {
        Mode& m = mModes[i];
        const int a = i >> 5 & 3, b = i >> 7 & 3;
        int w = 0, h = 0, r;
        bool dual = i >> 10 & 1, high = i >> 9 & 1;
        m = {};
        if (i & 3) {
            r = (i & 3) << 1 | (i >> 4 & 1);
            switch (i >> 2 & 3) {
                case 0:
                    w = b + 4, h = a + 2;
                    break;
                case 1:
                    w = b + 8, h = a + 2;
                    break;
                case 2:
                    w = a + 2, h = b + 8;
                    break;
                case 3:
                    if (b & 2)
                        w = (b & 1) + 2, h = a + 2;
                    else
                        w = a + 2, h = b + 6;
                    break;
            }
        } else {
            if ((i >> 6 & 7) == 7 || !(i & 15)) continue; // reserved, or one colour for all texels
            r = (i >> 2 & 3) << 1 | (i >> 4 & 1);
            switch (b) {
                case 0:
                    w = 12, h = a + 2;
                    break;
                case 1:
                    w = a + 2, h = 12;
                    break;
                case 2:
                    w = a + 6, h = (i >> 9 & 3) + 6, dual = high = false;
                    break;
                case 3:
                    w = a & 1 ? 10 : 6, h = 16 - w;
                    break;
            }
        }
        const int range = r - 2 + (high ? 6 : 0), n = w * h * (dual ? 2 : 1);
        if (r < 2 || w > blockWidth || h > blockHeight || n > 64) continue;
        const int bits = sequenceBits(kWeightRange[range], n);
        if (bits < 24 || bits > 96) continue;
        m = {static_cast<uint8_t>(w), static_cast<uint8_t>(h),    static_cast<uint8_t>(range),
             static_cast<uint8_t>(n), static_cast<uint8_t>(bits), dual};
        if (!mInfill[w][h]) mInfill[w][h] = makeInfill(w, h);
    }
}

const AstcDecoder& AstcDecoder::get(int blockWidth, int blockHeight, bool srgb) {
    static std::mutex lock;
    static const AstcDecoder* decoders[kMaxBlockSize + 1][kMaxBlockSize + 1][2];
    std::lock_guard<std::mutex> l(lock);
    const AstcDecoder*& d = decoders[blockWidth][blockHeight][srgb];
    if (!d) d = new AstcDecoder(blockWidth, blockHeight, srgb);
    return *d;
}

std::unique_ptr<AstcDecoder::InfillChunk[]> AstcDecoder::makeInfill(int gridWidth,
                                                                    int gridHeight) const {
    auto c = std::make_unique<InfillChunk[]>(mChunks * mBlockHeight);
    const int ds = (1024 + mBlockWidth / 2) / (mBlockWidth - 1),
              dt = (1024 + mBlockHeight / 2) / (mBlockHeight - 1);
    for (int y = 0; y < mBlockHeight; y++) {
        for (int x = 0; x < mBlockWidth; x++) {
            const int gs = (ds * x * (gridWidth - 1) + 32) >> 6,
                      gt = (dt * y * (gridHeight - 1) + 32) >> 6;
            const int fs = gs & 15, ft = gt & 15, first = (gs >> 4) + (gt >> 4) * gridWidth;
            const int w11 = (fs * ft + 8) >> 4;
            const int index[4] = {first, first + 1, first + gridWidth, first + gridWidth + 1};
            const int factor[4] = {16 - fs - ft + w11, fs - w11, ft - w11, w11};
            InfillChunk& to = c[y * mChunks + x / 8];
            for (int i = 0; i < 4; i++) {
                // the ones behind the grid's edge have the factor 0
                to.index[i][x % 8] = factor[i] ? index[i] : 0;
                to.factor[i][x % 8] = factor[i];
            }
        }
    }
    return c;
}

void AstcDecoder::fillBlock(uint32_t rgba, uint8_t* out, size_t stride) const {
    const uint32x4_t v = vdupq_n_u32(rgba);
    for (int y = 0; y < mBlockHeight; y++, out += stride) {
        for (int i = 0; i < mChunks * 2; i++) vst1q_u8(out + i * 16, vreinterpretq_u8_u32(v));
    }
}

void AstcDecoder::decodeBlock(const uint8_t* in, uint8_t* out, size_t stride) const {
    static constexpr uint32_t kError = 0xffff00ff;
    const AstcTables& t = mTables;
    uint32_t block[6]; // two more words, so that reads behind the end are harmless
    memcpy(block, in, 16);
    block[4] = block[5] = 0;
    const uint32_t head = block[0];
    const Mode& m = mModes[head & 0x7ff];

    if (!m.bits) {
        if ((head & 0x3ff) != 0x1fc) return fillBlock(kError, out, stride); // invalid or HDR
        // One colour. The texture coordinates where it is valid must be all ones or a real range.
        const uint64_t q = static_cast<uint64_t>(block[1]) << 32 | block[0];
        const unsigned s0 = q >> 12 & 0x1fff, s1 = q >> 25 & 0x1fff, t0 = q >> 38 & 0x1fff,
                       t1 = q >> 51 & 0x1fff;
        if ((s0 & s1 & t0 & t1) != 0x1fff && (s0 >= s1 || t0 >= t1))
            return fillBlock(kError, out, stride);
        return fillBlock((block[2] >> 8 & 0xff) | (block[2] >> 24) << 8 |
                                 (block[3] >> 8 & 0xff) << 16 | (block[3] >> 24) << 24,
                         out, stride);
    }

    // How many colours are there, and in which form?
    const uint8_t* p = reinterpret_cast<const uint8_t*>(block);
    const int parts = (head >> 11 & 3) + 1;
    int mode[4], pairs = 0, used, below = 128 - m.bits; // bits used at the start; end of the rest
    if (parts == 1) {
        mode[0] = head >> 13 & 15;
        pairs = (mode[0] >> 2) + 1;
        used = 17;
    } else {
        if (m.dualPlane && parts == 4) return fillBlock(kError, out, stride);
        const unsigned c = head >> 23 & 63;
        used = 29;
        if (c & 3) { // a mode per partition; the bits that don't fit are in front of the weights
            const int extra = 3 * parts - 4, base = (c & 3) - 1;
            below -= extra;
            const unsigned all = c >> 2 | (bitsAt(p, below) & ((1 << extra) - 1)) << 4;
            for (int i = 0; i < parts; i++) {
                mode[i] = (base + (all >> i & 1)) << 2 | (all >> (parts + 2 * i) & 3);
                pairs += (mode[i] >> 2) + 1;
            }
        } else {
            for (int i = 0; i < parts; i++) mode[i] = c >> 2;
            pairs = parts * ((c >> 4) + 1);
        }
    }
    int channel = -1; // the one with its own weights
    if (m.dualPlane) {
        below -= 2;
        channel = bitsAt(p, below) & 3;
    }
    if (pairs > 9 || below < used) return fillBlock(kError, out, stride);
    const int range = t.colorRange[pairs][below - used];
    if (range == 255) return fillBlock(kError, out, stride);

    uint8_t values[32];
    Endpoints ends;
    readSequence(p, used, pairs * 2, kColorRange[range], t.color[range], t, values);
    for (int i = 0, at = 0; i < parts; i++) {
        decodeEndpoints(mode[i], values + at, i, ends);
        at += ((mode[i] >> 2) + 1) * 2;
    }

    // The weights are stored backwards from the end of the block.
    uint32_t mirrored[6] = {__builtin_bitreverse32(block[3]),
                            __builtin_bitreverse32(block[2]),
                            __builtin_bitreverse32(block[1]),
                            __builtin_bitreverse32(block[0]),
                            0,
                            0};
    alignas(16) uint8_t grid[2][72]; // by plane
    readSequence(reinterpret_cast<const uint8_t*>(mirrored), 0, m.weights, kWeightRange[m.range],
                 t.weight[m.range], t, grid[0]);
    const int planes = m.dualPlane ? 2 : 1, perPlane = m.weights / planes;
    if (m.dualPlane) { // they take turns
        for (int i = 0; i < perPlane; i += 16) {
            const uint8x16x2_t v = vld2q_u8(grid[0] + i * 2);
            vst1q_u8(grid[1] + i, v.val[1]);
            vst1q_u8(grid[0] + i, v.val[0]);
        }
    }

    const InfillChunk* fill = mInfill[m.gridWidth][m.gridHeight].get();
    uint8x8x4_t low[2], high[2];
    for (int i = 0; i < planes; i++) {
        for (int k = 0; k < 4; k++) {
            low[i].val[k] = vld1_u8(grid[i] + k * 8);
            high[i].val[k] = vld1_u8(grid[i] + 32 + k * 8);
        }
    }
    const bool large = perPlane > 32, srgb = mSrgb;
    auto weights = [&](int plane, const InfillChunk& c) {
        uint16x8_t sum = vdupq_n_u16(0);
        for (int k = 0; k < 4; k++) {
            const uint8x8_t index = vld1_u8(c.index[k]);
            uint8x8_t v = vtbl4_u8(low[plane], index);
            if (large) v = vtbx4_u8(v, high[plane], vsub_u8(index, vdup_n_u8(32)));
            sum = vmlal_u8(sum, v, vld1_u8(c.factor[k]));
        }
        return vrshrn_n_u16(sum, 4);
    };

    uint8x8_t a[4], b[4];
    for (int c = 0; c < 4; c++) {
        a[c] = parts == 1 ? vdup_n_u8(ends.v[0][c][0]) : vld1_u8(ends.v[0][c]);
        b[c] = parts == 1 ? vdup_n_u8(ends.v[1][c][0]) : vld1_u8(ends.v[1][c]);
    }
    if (parts == 1 && !m.dualPlane) {
        for (int y = 0; y < mBlockHeight; y++, out += stride) {
            for (int x = 0; x < mChunks; x++) {
                const uint8x8_t w = weights(0, *fill++);
                uint8x8x4_t px;
                for (int c = 0; c < 4; c++) px.val[c] = mix(a[c], b[c], w, srgb);
                vst4_u8(out + x * 32, px);
            }
        }
        return;
    }
    const Partitions which(head >> 13 & 1023, parts, mBlockWidth * mBlockHeight < 31);
    for (int y = 0; y < mBlockHeight; y++, out += stride) {
        for (int x = 0; x < mChunks; x++, fill++) {
            const uint8x8_t w = weights(0, *fill), w2 = m.dualPlane ? weights(1, *fill) : w;
            const uint8x8_t part = parts == 1 ? vdup_n_u8(0) : which.at(x * 8, y);
            uint8x8x4_t px;
            for (int c = 0; c < 4; c++) {
                px.val[c] = mix(vtbl1_u8(a[c], part), vtbl1_u8(b[c], part), c == channel ? w2 : w,
                                srgb);
            }
            vst4_u8(out + x * 32, px);
        }
    }
}

void AstcDecoder::decodeRow(const uint8_t* in, int blocks, uint8_t* out, size_t stride) const {
    // From left to right: a block may write behind its own right edge, which the next one corrects.
    for (int i = 0; i < blocks; i++) decodeBlock(in + i * 16, out + i * mBlockWidth * 4, stride);
}

} // namespace gles
} // namespace android

#endif // __ARM_NEON
