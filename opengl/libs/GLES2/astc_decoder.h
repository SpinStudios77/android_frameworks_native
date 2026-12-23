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

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>

namespace android {
namespace gles {

struct AstcTables; // what all decoders share

/**
 * Decodes ASTC blocks of one 2D block size (LDR profile) to RGBA8, with NEON.
 *
 * An object can be used by several threads at once. It holds tables of up to 200 KB, so the
 * shared ones from get() should be used.
 */
class AstcDecoder {
public:
    static constexpr int kMaxBlockSize = 12;
    // Texels per row that decodeRow() may write behind the last block.
    static constexpr int kPadding = 16;

    /**
     * @brief  The shared decoder of a block size
     * @param  blockWidth   texels per block, one of the 14 sizes of the ASTC specification
     * @param  blockHeight  rows per block
     * @param  srgb         whether the texture format is an sRGB one (it rounds differently)
     * @return the decoder; it stays valid
     */
    static const AstcDecoder& get(int blockWidth, int blockHeight, bool srgb);

    /**
     * @brief  Decodes a row of blocks
     * @param  in      blocks, 16 bytes each
     * @param  blocks  number of blocks
     * @param  out     receives blockHeight rows of RGBA8 texels
     * @param  stride  bytes from one row to the next; must leave room for kPadding more texels
     * @return nothing. Invalid blocks become magenta, as the specification wants it.
     */
    void decodeRow(const uint8_t* in, int blocks, uint8_t* out, size_t stride) const;

private:
    // What the lowest 11 bits of a block say.
    struct Mode {
        uint8_t gridWidth, gridHeight; // size of the weight grid
        uint8_t range;                 // index of the weights' value range
        uint8_t weights;               // number of stored weights, for both planes
        uint8_t bits;                  // size of the stored weights; 0 if the mode is invalid
        bool dualPlane;                // one colour channel has weights of its own
    };
    // For eight texels: which four weights of the grid they use, and how much of each.
    struct InfillChunk {
        uint8_t index[4][8];
        uint8_t factor[4][8];
    };

    AstcDecoder(int blockWidth, int blockHeight, bool srgb);

    /**
     * @brief  Decodes one block
     * @param  in      the block
     * @param  out     receives the texels, in units of 8 per row
     * @param  stride  bytes from one row to the next
     * @return nothing
     */
    void decodeBlock(const uint8_t* in, uint8_t* out, size_t stride) const;

    /**
     * @brief  Fills a block with one colour
     * @param  rgba    the colour, red in the lowest byte
     * @param  out     receives the texels
     * @param  stride  bytes from one row to the next
     * @return nothing
     */
    void fillBlock(uint32_t rgba, uint8_t* out, size_t stride) const;

    /**
     * @brief  Makes the table to enlarge a weight grid to the block's size
     * @param  gridWidth   weights per row
     * @param  gridHeight  rows of weights
     * @return mChunks * mBlockHeight entries, row by row
     */
    std::unique_ptr<InfillChunk[]> makeInfill(int gridWidth, int gridHeight) const;

    const AstcTables& mTables;
    const int mBlockWidth, mBlockHeight;
    const int mChunks; // groups of eight texels per row
    const bool mSrgb;
    Mode mModes[2048];
    // By grid width and height
    std::unique_ptr<InfillChunk[]> mInfill[kMaxBlockSize + 1][kMaxBlockSize + 1];
};

} // namespace gles
} // namespace android
