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

#include "astc_emulation.h"

#include <GLES2/gl2ext.h>
#include <log/log.h>
#include <pthread.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include "../egl_impl.h"
#include "../hooks.h"
#include "astc_decoder.h"
#include "etc2_encoder.h"

namespace android {
namespace gles {

namespace {

constexpr GLenum kFirstLinear = GL_COMPRESSED_RGBA_ASTC_4x4_KHR;
constexpr GLenum kFirstSrgb = GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR;
constexpr int kFormats = 14; // of each kind

/**
 * @brief  Whether a format is one of GL_KHR_texture_compression_astc_ldr
 * @param  format  internal format
 * @return true if it is
 */
constexpr bool isAstc(GLenum format) {
    return format - kFirstLinear < kFormats || format - kFirstSrgb < kFormats;
}

} // namespace

#if defined(__ARM_NEON) // the converter is written for it

namespace {

/** @brief The driver's functions. @return them, for the current context */
const gl_hooks_t::gl_t& driver() {
    return getGlThreadSpecific()->gl;
}

// ------------------------------------------------------------------------------------- formats

// An ASTC format and what it becomes.
struct Format {
    int blockWidth, blockHeight;
    bool srgb;
    GLenum etc2;

    /** @brief Describes a format. @param astc one for which isAstc() is true */
    explicit Format(GLenum astc) {
        static constexpr uint8_t kSize[kFormats][2] = {{4, 4},   {5, 4},  {5, 5},  {6, 5},
                                                       {6, 6},   {8, 5},  {8, 6},  {8, 8},
                                                       {10, 5},  {10, 6}, {10, 8}, {10, 10},
                                                       {12, 10}, {12, 12}};
        srgb = astc >= kFirstSrgb;
        const uint8_t* size = kSize[astc - (srgb ? kFirstSrgb : kFirstLinear)];
        blockWidth = size[0];
        blockHeight = size[1];
        etc2 = srgb ? GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC : GL_COMPRESSED_RGBA8_ETC2_EAC;
    }

    /**
     * @brief  Size of an image in this format
     * @param  width, height  its size in texels
     * @return the number of bytes; -1 if the size is negative
     */
    int64_t bytes(int width, int height) const {
        if (width < 0 || height < 0) return -1;
        return (int64_t{width} + blockWidth - 1) / blockWidth *
                ((int64_t{height} + blockHeight - 1) / blockHeight) * 16;
    }

    /** @brief Whether every block consists of whole ETC2 blocks. @return true if so */
    bool fitsEtc2() const { return blockWidth % 4 == 0 && blockHeight % 4 == 0; }
};

/** @brief Rounds up to whole ETC2 blocks. @param v texels @return a multiple of 4 */
constexpr int align4(int v) {
    return (v + 3) & ~3;
}

/** @brief Size of an ETC2 image. @param width, height its size in texels @return bytes */
constexpr size_t etc2Bytes(int width, int height) {
    return static_cast<size_t>(align4(width)) * align4(height);
}

// ---------------------------------------------------------------------------------- conversion

/**
 * @brief  Decodes rows of blocks
 * @param  decoder  for the image's format
 * @param  in       the image's blocks
 * @param  f        its format
 * @param  width    texels per row
 * @param  height   rows
 * @param  y        first row to decode, a multiple of the block height
 * @param  rows     number of rows, a multiple of the block height; only those in the image count
 * @param  out      receives RGBA8 texels
 * @param  stride   bytes from one row to the next, see rowBytes()
 * @return nothing
 */
void decodeRows(const AstcDecoder& decoder, const uint8_t* in, const Format& f, int width,
                int height, int y, int rows, uint8_t* out, size_t stride) {
    const int blocks = (width + f.blockWidth - 1) / f.blockWidth;
    for (int end = std::min(y + rows, height); y < end; y += f.blockHeight) {
        decoder.decodeRow(in + static_cast<size_t>(y / f.blockHeight) * blocks * 16, blocks, out,
                          stride);
        out += f.blockHeight * stride;
    }
}

/**
 * @brief  Size of a row of decoded texels, with the space that the decoder and the encoder need
 * @param  f      format
 * @param  width  texels per row
 * @return bytes
 */
size_t rowBytes(const Format& f, int width) {
    return static_cast<size_t>((width + f.blockWidth - 1) / f.blockWidth * f.blockWidth +
                               AstcDecoder::kPadding) *
            4;
}

// An image on its way from ASTC to ETC2. Several threads can work on it.
class Conversion {
public:
    /**
     * @brief  Prepares a conversion
     * @param  f       format of the image
     * @param  in      its blocks
     * @param  width   its size in texels
     * @param  height  rows
     * @param  out     receives etc2Bytes() bytes
     */
    Conversion(const Format& f, const uint8_t* in, int width, int height, uint8_t* out)
          : mFormat(f),
            mDecoder(AstcDecoder::get(f.blockWidth, f.blockHeight, f.srgb)),
            mIn(in),
            mWidth(width),
            mHeight(height),
            mOut(out),
            mRows(std::lcm(f.blockHeight, 4)) {}

    /**
     * @brief  Converts the image; large ones with the help of other threads
     * @return false if there wasn't enough memory
     */
    bool run() {
        static constexpr int kMaxHelpers = 3;
        const int64_t texels = int64_t{mWidth} * mHeight;
        const int strips = (mHeight + mRows - 1) / mRows;
        int helpers = kMaxHelpers;
        if (texels < 200000) helpers = texels < 40000 ? 0 : 1;
        helpers = std::min(helpers, strips - 1);
        pthread_t thread[kMaxHelpers];
        int started = 0;
        if (helpers > 0) {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setstacksize(&attr, 64 * 1024);
            auto help = [](void* c) -> void* {
                static_cast<Conversion*>(c)->work();
                return nullptr;
            };
            while (started < helpers && !pthread_create(&thread[started], &attr, help, this))
                started++;
            pthread_attr_destroy(&attr);
        }
        work();
        for (int i = 0; i < started; i++) pthread_join(thread[i], nullptr);
        return mDone == strips;
    }

private:
    /** @brief Converts one strip after the other until none is left. @return nothing */
    void work() {
        const size_t stride = rowBytes(mFormat, mWidth);
        const std::unique_ptr<uint8_t[]> strip(new (std::nothrow) uint8_t[stride * mRows]);
        if (!strip) return;
        const int width = align4(mWidth);
        for (int y; (y = mNext++ * mRows) < mHeight; mDone++) {
            decodeRows(mDecoder, mIn, mFormat, mWidth, mHeight, y, mRows, strip.get(), stride);
            // What is outside of the image becomes the same as its edge: that costs no quality.
            const int rows = std::min(mRows, mHeight - y);
            for (int i = 0; i < rows && width > mWidth; i++) {
                uint32_t* row = reinterpret_cast<uint32_t*>(strip.get() + i * stride);
                std::fill(row + mWidth, row + width, row[mWidth - 1]);
            }
            for (int i = rows; i < align4(rows); i++) {
                memcpy(strip.get() + i * stride, strip.get() + (rows - 1) * stride, width * 4);
            }
            for (int i = 0; i < rows; i += 4) {
                etc2EncodeRow(strip.get() + i * stride, stride, width / 4,
                              mOut + static_cast<size_t>(y + i) * width);
            }
        }
    }

    const Format mFormat;
    const AstcDecoder& mDecoder;
    const uint8_t* const mIn;
    const int mWidth, mHeight;
    uint8_t* const mOut;
    const int mRows; // of a strip: whole blocks in both formats
    std::atomic<int> mNext{0}, mDone{0};
};

/**
 * @brief  Converts an image
 * @param  f       its format
 * @param  in      its blocks
 * @param  width   its size in texels, not 0
 * @param  height  rows, not 0
 * @return etc2Bytes() bytes, or null if there isn't enough memory
 */
std::unique_ptr<uint8_t[]> convert(const Format& f, const uint8_t* in, int width, int height) {
    std::unique_ptr<uint8_t[]> out(new (std::nothrow) uint8_t[etc2Bytes(width, height)]);
    if (!out || !Conversion(f, in, width, height, out.get()).run()) {
        ALOGE("not enough memory to convert an ASTC image with %d x %d texels", width, height);
        return nullptr;
    }
    return out;
}

// ------------------------------------------------------------------------------------- uploads

// The blocks that an app uploads. If they are in a buffer object, it is unbound as long as this
// exists: the converted image is in the memory.
class Source {
public:
    /**
     * @brief  Finds the blocks
     * @param  data  what the app has passed: address, offset in the buffer object, or null
     * @param  size  number of bytes
     */
    Source(const void* data, GLsizei size) : mBlocks(static_cast<const uint8_t*>(data)) {
        if (!size) {
            mBlocks = nullptr;
            return;
        }
        const auto& gl = driver();
        gl.glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &mBuffer);
        if (!mBuffer) return;
        mBlocks = static_cast<const uint8_t*>(gl.glMapBufferRange(GL_PIXEL_UNPACK_BUFFER,
                                                                  reinterpret_cast<GLintptr>(data),
                                                                  size, GL_MAP_READ_BIT));
        mFailed = !mBlocks;
        if (mFailed) return;
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    }

    /** @brief Binds the buffer object again. */
    ~Source() {
        if (!mBuffer || mFailed) return;
        const auto& gl = driver();
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, mBuffer);
        gl.glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER);
    }

    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    /** @brief The blocks. @return their address, or null if there are none */
    const uint8_t* blocks() const { return mBlocks; }

    /** @brief Whether reading the buffer object failed, with an error of the driver. @return so */
    bool failed() const { return mFailed; }

private:
    const uint8_t* mBlocks;
    GLint mBuffer = 0;
    bool mFailed = false;
};

// Where an image or a part of it belongs.
struct Place {
    GLenum target;
    GLint level;
    int x, y;
    int layer; // of an array texture, or -1
    int width, height;

    /**
     * @brief  A part of this place
     * @param  dx, dy  where it starts, from the start of this one
     * @param  w, h    its size
     * @return the part
     */
    Place resized(int dx, int dy, int w, int h) const {
        return {target, level, x + dx, y + dy, layer, w, h};
    }

    /**
     * @brief  Uploads an ETC2 image to this place
     * @param  f     format
     * @param  etc2  its blocks
     * @return nothing
     */
    void upload(const Format& f, const uint8_t* etc2) const {
        const auto& gl = driver();
        const GLsizei size = etc2Bytes(width, height);
        if (layer < 0) {
            gl.glCompressedTexSubImage2D(target, level, x, y, width, height, f.etc2, size, etc2);
        } else {
            gl.glCompressedTexSubImage3D(target, level, x, y, layer, width, height, 1, f.etc2, size,
                                         etc2);
        }
    }
};

// ---------------------------------------------------------------- parts of textures

/*
 * An app may replace any part of a texture that consists of whole ASTC blocks. There are two cases
 * in which this isn't simply the same with ETC2 blocks, and this class deals with them:
 *
 * - If the size of the ASTC blocks isn't a multiple of 4, a part can end in the middle of an ETC2
 *   block. The texels of such blocks are remembered until the rest has been uploaded, too.
 *
 * - If the size of the level isn't a multiple of 4, a part can end at its right or lower edge.
 *   OpenGL ES allows that, but Qualcomm's driver only if the part reaches the corner between them.
 *   So the last column and the last row are always uploaded up to that corner, and their blocks
 *   are remembered for this.
 *
 * Textures are told apart by their names. If contexts that share nothing use the same name for such
 * textures, some texels at the edges of the parts can become wrong, but nothing worse happens.
 */
class Parts {
public:
    /** @brief The only object of this class. @return it */
    static Parts& get() {
        // Never deleted: other threads could still use it while the process ends.
        static Parts* const parts = new Parts;
        return *parts;
    }

    /**
     * @brief  Takes note of a new level of the texture that is bound
     * @param  f       format
     * @param  target  where it is bound
     * @param  level   number of the level
     * @param  width   its size in texels
     * @param  height  rows
     * @param  blank   whether it was created without an image
     * @return nothing
     */
    void define(const Format& f, GLenum target, int level, int width, int height, bool blank) {
        const bool simple = f.fitsEtc2() && width % 4 == 0 && height % 4 == 0;
        const bool tiny = width <= 4 && height <= 4; // these can only be replaced as a whole
        const std::pair<GLuint, int> key(boundTexture(target), level);
        const std::lock_guard<std::mutex> lock(mLock);
        mLevels.erase(key);
        if (simple || tiny || width <= 0 || height <= 0) return;
        Level& l = mLevels[key];
        l.width = width;
        l.height = height;
        l.blank = blank;
    }

    /**
     * @brief  Uploads a part of a level if that needs special care
     * @param  f   format
     * @param  p   place
     * @param  in  ASTC blocks
     * @return false if it doesn't, or if the place isn't valid (the driver then sets the error)
     */
    bool upload(const Format& f, const Place& p, const uint8_t* in) {
        const GLuint texture = boundTexture(p.target);
        const std::lock_guard<std::mutex> lock(mLock);
        const auto it = mLevels.find({texture, p.level});
        if (it == mLevels.end()) return false;
        Level& l = it->second;
        if (p.x < 0 || p.y < 0 || p.x > l.width - p.width || p.y > l.height - p.height)
            return false;
        if (p.width == l.width && p.height == l.height) { // everything
            const int layer = layerOf(p);
            std::erase_if(l.unfinished, [&](const auto& b) { return b.first.layer == layer; });
            std::erase_if(l.edge, [&](const auto& b) { return b.first.layer == layer; });
            l.blank = false;
            return false;
        }

        // The ETC2 blocks that contain the part
        Place whole = p;
        whole.x = p.x & ~3;
        whole.y = p.y & ~3;
        whole.width = std::min(align4(p.x + p.width), l.width) - whole.x;
        whole.height = std::min(align4(p.y + p.height), l.height) - whole.y;
        const bool complete = whole.width == p.width && whole.height == p.height;
        if (complete && whole.width % 4 == 0 && whole.height % 4 == 0) return false;
        if (const auto etc2 =
                    complete ? convert(f, in, p.width, p.height) : merge(l, f, p, whole, in)) {
            put(l, f, whole, etc2.get());
        }
        return true;
    }

private:
    // Which ETC2 block it is
    struct Position {
        int layer, row, column;
        auto operator<=>(const Position&) const = default;
    };
    // An ETC2 block of which only some texels are known
    struct Unfinished {
        uint32_t texel[16];
        uint16_t known; // a bit for each
    };
    struct Level {
        int width, height;
        bool blank; // all that isn't known yet is undefined
        std::map<Position, Unfinished> unfinished;
        // The last column and the last row, if the size isn't a multiple of 4
        std::map<Position, std::array<uint8_t, 16>> edge;
    };
    static constexpr size_t kMaxUnfinished = 20000; // per level; that is about 2 MB

    Parts() = default;

    /**
     * @brief  The name of a texture
     * @param  target  where it is bound
     * @return the name
     */
    static GLuint boundTexture(GLenum target) {
        GLint name = 0;
        driver().glGetIntegerv(target == GL_TEXTURE_2D ? GL_TEXTURE_BINDING_2D
                                       : target == GL_TEXTURE_2D_ARRAY
                                       ? GL_TEXTURE_BINDING_2D_ARRAY
                                       : GL_TEXTURE_BINDING_CUBE_MAP,
                               &name);
        return name;
    }

    /** @brief Tells layers and the sides of a cube apart. @param p place @return a number */
    static int layerOf(const Place& p) { return p.layer >= 0 ? p.layer : p.target; }

    /**
     * @brief  Converts a part that doesn't consist of whole ETC2 blocks
     * @param  l      level
     * @param  f      format
     * @param  p      place of the part
     * @param  whole  place of the ETC2 blocks that contain it
     * @param  in     ASTC blocks
     * @return ETC2 blocks. The texels in them that don't belong to the part are what was uploaded
     *         there before, or like the nearest one of the part. Null if there isn't enough memory.
     */
    static std::unique_ptr<uint8_t[]> merge(Level& l, const Format& f, const Place& p,
                                            const Place& whole, const uint8_t* in) {
        const int columns = align4(whole.width) / 4, rows = align4(whole.height) / 4;
        const int stride = columns * 4 + 4; // the encoder may read another block
        const size_t decoded = rowBytes(f, p.width);
        const std::unique_ptr<uint32_t[]> texels(new (std::nothrow) uint32_t[stride * rows * 4]);
        const std::unique_ptr<uint8_t[]> strip(new (std::nothrow) uint8_t[decoded * f.blockHeight]);
        std::unique_ptr<uint8_t[]> etc2(new (std::nothrow) uint8_t[columns * rows * 16]);
        if (!texels || !strip || !etc2) {
            ALOGE("not enough memory to convert a part of an ASTC image");
            return nullptr;
        }
        // Both take coordinates in the level.
        auto texel = [&](int x, int y) -> uint32_t& {
            return texels[(y - whole.y) * stride + x - whole.x];
        };
        const int right = p.x + p.width, bottom = p.y + p.height;
        auto inPart = [&](int x, int y) { return x >= p.x && y >= p.y && x < right && y < bottom; };

        const AstcDecoder& decoder = AstcDecoder::get(f.blockWidth, f.blockHeight, f.srgb);
        for (int y = 0; y < p.height; y += f.blockHeight) {
            decodeRows(decoder, in, f, p.width, p.height, y, f.blockHeight, strip.get(), decoded);
            for (int i = 0; i < f.blockHeight && y + i < p.height; i++) {
                memcpy(&texel(p.x, p.y + y + i), strip.get() + i * decoded, p.width * 4);
            }
        }

        for (int y = whole.y; y < whole.y + rows * 4; y += 4) {
            for (int x = whole.x; x < whole.x + columns * 4; x += 4) {
                if (inPart(x, y) && inPart(x + 3, y + 3)) continue;
                const Position position = {layerOf(p), y / 4, x / 4};
                Unfinished& u = l.unfinished[position];
                const int endX = std::min(x + 4, l.width), endY = std::min(y + 4, l.height);
                bool finished = true;
                for (int ty = y; ty < endY; ty++) {
                    for (int tx = x; tx < endX; tx++) {
                        const int i = (ty - y) * 4 + tx - x;
                        if (inPart(tx, ty)) {
                            u.texel[i] = texel(tx, ty);
                            u.known |= 1 << i;
                        } else if (u.known >> i & 1) {
                            texel(tx, ty) = u.texel[i];
                        } else {
                            texel(tx, ty) = texel(std::clamp(tx, p.x, right - 1),
                                                  std::clamp(ty, p.y, bottom - 1));
                            finished = false;
                        }
                    }
                }
                // What is outside of the level becomes the same as its edge, as in Conversion.
                for (int i = 0; i < 16; i++) {
                    const int tx = x + i % 4, ty = y + i / 4;
                    if (tx >= endX || ty >= endY) {
                        texel(tx, ty) = texel(std::min(tx, endX - 1), std::min(ty, endY - 1));
                    }
                }
                if (finished) l.unfinished.erase(position);
            }
        }
        if (l.unfinished.size() > kMaxUnfinished) l.unfinished.clear();

        for (int i = 0; i < rows; i++) {
            etc2EncodeRow(reinterpret_cast<const uint8_t*>(texels.get() + i * 4 * stride),
                          stride * 4, columns, etc2.get() + i * columns * 16);
        }
        return etc2;
    }

    /**
     * @brief  Uploads whole ETC2 blocks, in a way that the driver accepts
     * @param  l     level
     * @param  f     format
     * @param  p     place; its size is a multiple of 4, except at the edge of the level
     * @param  etc2  the blocks
     * @return nothing
     */
    static void put(Level& l, const Format& f, const Place& p, const uint8_t* etc2) {
        const int columns = align4(p.width) / 4, rows = align4(p.height) / 4;
        const int width = p.width & ~3, height = p.height & ~3; // without the last column and row
        for (int i = 0; i < rows * columns; i++) {
            const int row = i / columns, column = i % columns;
            if (column * 4 < width && row * 4 < height) continue;
            memcpy(l.edge[{layerOf(p), p.y / 4 + row, p.x / 4 + column}].data(), etc2 + i * 16, 16);
        }
        const int toRight = l.width - p.x, toBottom = l.height - p.y; // what is left to the corner
        if ((width == p.width && height == p.height) ||
            (p.width == toRight && p.height == toBottom)) {
            p.upload(f, etc2);
            return;
        }
        if (width && height) {
            std::vector<uint8_t> inner(static_cast<size_t>(width) * height);
            for (int i = 0; i < height / 4; i++) {
                memcpy(&inner[i * width * 4], etc2 + i * columns * 16, width * 4);
            }
            p.resized(0, 0, width, height).upload(f, inner.data());
        }
        if (width < p.width) putEdge(l, f, p.resized(width, 0, p.width - width, toBottom));
        if (height < p.height) putEdge(l, f, p.resized(0, height, toRight, p.height - height));
    }

    /**
     * @brief  Uploads the end of the last column or row, from the blocks that are known. If they
     *         aren't, and there is an image already, that is left as it is.
     * @param  l  level
     * @param  f  format
     * @param  p  place, which ends at the corner
     * @return nothing
     */
    static void putEdge(const Level& l, const Format& f, const Place& p) {
        const int columns = align4(p.width) / 4, rows = align4(p.height) / 4;
        std::vector<uint8_t> etc2(columns * rows * 16);
        for (int i = 0; i < rows * columns; i++) {
            const auto it = l.edge.find({layerOf(p), p.y / 4 + i / columns, p.x / 4 + i % columns});
            if (it != l.edge.end()) {
                memcpy(&etc2[i * 16], it->second.data(), 16);
            } else if (!l.blank) {
                return;
            }
        }
        p.upload(f, etc2.data());
    }

    std::mutex mLock;
    std::map<std::pair<GLuint, int>, Level> mLevels; // by the texture and the number of the level
};

/**
 * @brief  Converts an image or a part of one and uploads it into an existing level
 * @param  f       format
 * @param  p       place
 * @param  blocks  ASTC blocks
 * @return nothing
 */
void convertAndUpload(const Format& f, const Place& p, const uint8_t* blocks) {
    if (!p.width || !p.height) return;
    if (Parts::get().upload(f, p, blocks)) return;
    if (const auto etc2 = convert(f, blocks, p.width, p.height)) p.upload(f, etc2.get());
}

} // namespace

// ------------------------------------------------------------------------------------ functions

// A size that is wrong for sure: the driver then sets the error that OpenGL ES wants.
constexpr GLsizei kWrongSize = -1;

bool emulatesAstc(GLenum format) {
    return isAstc(format) && egl_offers_astc_to_current_context();
}

void astcTexImage2D(GLenum target, GLint level, GLenum format, GLsizei width, GLsizei height,
                    GLint border, GLsizei imageSize, const void* data) {
    const Format f(format);
    const auto& gl = driver();
    if (imageSize != f.bytes(width, height) || border) {
        gl.glCompressedTexImage2D(target, level, f.etc2, width, height, border, kWrongSize, data);
        return;
    }
    const Source source(data, imageSize);
    if (source.failed()) return;
    std::unique_ptr<uint8_t[]> etc2;
    if (source.blocks() && imageSize) etc2 = convert(f, source.blocks(), width, height);
    gl.glCompressedTexImage2D(target, level, f.etc2, width, height, 0, etc2Bytes(width, height),
                              etc2.get());
    Parts::get().define(f, target, level, width, height, !etc2);
}

void astcTexImage3D(GLenum target, GLint level, GLenum format, GLsizei width, GLsizei height,
                    GLsizei depth, GLint border, GLsizei imageSize, const void* data) {
    const Format f(format);
    const auto& gl = driver();
    const int64_t layer = f.bytes(width, height), etc2 = layer < 0 ? -1 : etc2Bytes(width, height);
    if (depth < 0 || layer < 0 || imageSize != layer * depth || border ||
        etc2 * depth > INT32_MAX) {
        gl.glCompressedTexImage3D(target, level, f.etc2, width, height, depth, border, kWrongSize,
                                  data);
        return;
    }
    const Source source(data, imageSize);
    if (source.failed()) return;
    gl.glCompressedTexImage3D(target, level, f.etc2, width, height, depth, 0, etc2 * depth,
                              nullptr);
    Parts::get().define(f, target, level, width, height, true);
    for (int z = 0; z < depth && source.blocks(); z++) {
        convertAndUpload(f, {target, level, 0, 0, z, width, height}, source.blocks() + z * layer);
    }
}

void astcTexSubImage2D(GLenum target, GLint level, GLint x, GLint y, GLsizei width, GLsizei height,
                       GLenum format, GLsizei imageSize, const void* data) {
    const Format f(format);
    if (imageSize != f.bytes(width, height)) {
        driver().glCompressedTexSubImage2D(target, level, x, y, width, height, f.etc2, kWrongSize,
                                           data);
        return;
    }
    const Source source(data, imageSize);
    if (source.blocks())
        convertAndUpload(f, {target, level, x, y, -1, width, height}, source.blocks());
}

void astcTexSubImage3D(GLenum target, GLint level, GLint x, GLint y, GLint z, GLsizei width,
                       GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize,
                       const void* data) {
    const Format f(format);
    const int64_t layer = f.bytes(width, height);
    if (depth < 0 || z < 0 || layer < 0 || imageSize != layer * depth) {
        driver().glCompressedTexSubImage3D(target, level, x, y, z, width, height, depth, f.etc2,
                                           kWrongSize, data);
        return;
    }
    const Source source(data, imageSize);
    for (int i = 0; i < depth && source.blocks(); i++) {
        convertAndUpload(f, {target, level, x, y, z + i, width, height},
                         source.blocks() + i * layer);
    }
}

void astcTexStorage2D(GLenum target, GLsizei levels, GLenum format, GLsizei width, GLsizei height) {
    const Format f(format);
    driver().glTexStorage2D(target, levels, f.etc2, width, height);
    for (int i = 0; i < levels && i < 16; i++) {
        Parts::get().define(f, target, i, std::max(width >> i, 1), std::max(height >> i, 1), true);
    }
}

void astcTexStorage3D(GLenum target, GLsizei levels, GLenum format, GLsizei width, GLsizei height,
                      GLsizei depth) {
    const Format f(format);
    driver().glTexStorage3D(target, levels, f.etc2, width, height, depth);
    for (int i = 0; i < levels && i < 16; i++) {
        Parts::get().define(f, target, i, std::max(width >> i, 1), std::max(height >> i, 1), true);
    }
}

#else // without NEON, libEGL doesn't offer the extension

bool emulatesAstc(GLenum) {
    return false;
}

void astcTexImage2D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void*) {}
void astcTexImage3D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void*) {
}
void astcTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei,
                       const void*) {}
void astcTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum,
                       GLsizei, const void*) {}
void astcTexStorage2D(GLenum, GLsizei, GLenum, GLsizei, GLsizei) {}
void astcTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei) {}

#endif

} // namespace gles
} // namespace android
