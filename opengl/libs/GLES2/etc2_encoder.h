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

namespace android {
namespace gles {

/**
 * @brief  Encodes a row of 4x4 blocks as GL_COMPRESSED_RGBA8_ETC2_EAC, made for speed (with NEON)
 * @param  in      4 rows of RGBA8 texels; if the number of blocks is odd, the 4 texels behind the
 *                 last one are read as well
 * @param  stride  bytes from one row to the next
 * @param  blocks  number of blocks
 * @param  out     receives 16 bytes per block
 * @return nothing
 */
void etc2EncodeRow(const uint8_t* in, size_t stride, int blocks, uint8_t* out);

} // namespace gles
} // namespace android
