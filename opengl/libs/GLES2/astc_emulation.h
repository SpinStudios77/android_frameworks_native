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

#include <GLES3/gl3.h>

/*
 * GL_KHR_texture_compression_astc_ldr for GPUs that can't read ASTC textures, but ETC2 ones, such
 * as the Adreno 330. There are games that come with ASTC textures only, and without the extension
 * some of them don't even say so, but draw everything in black.
 *
 * libEGL adds the extension to the driver's list for the apps that shall have it (see
 * offersAstc() in egl_object.cpp). The functions below stand in for the ones of OpenGL ES 3.0 when
 * an app then uses an ASTC format: the textures are created with the format
 * GL_COMPRESSED_RGBA8_ETC2_EAC or its sRGB counterpart, and images are converted while they are
 * uploaded. They have the parameters of the functions they are named after.
 */

namespace android {
namespace gles {

/**
 * @brief  Whether a format needs the functions below
 * @param  format  internal format of a texture
 * @return true if it is an ASTC one that only the wrapper offers to the current context
 */
bool emulatesAstc(GLenum format);

/** @brief glCompressedTexImage2D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexImage2D(GLenum target, GLint level, GLenum format, GLsizei width, GLsizei height,
                    GLint border, GLsizei imageSize, const void* data);

/** @brief glCompressedTexImage3D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexImage3D(GLenum target, GLint level, GLenum format, GLsizei width, GLsizei height,
                    GLsizei depth, GLint border, GLsizei imageSize, const void* data);

/** @brief glCompressedTexSubImage2D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexSubImage2D(GLenum target, GLint level, GLint x, GLint y, GLsizei width, GLsizei height,
                       GLenum format, GLsizei imageSize, const void* data);

/** @brief glCompressedTexSubImage3D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexSubImage3D(GLenum target, GLint level, GLint x, GLint y, GLint z, GLsizei width,
                       GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize,
                       const void* data);

/** @brief glTexStorage2D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexStorage2D(GLenum target, GLsizei levels, GLenum format, GLsizei width, GLsizei height);

/** @brief glTexStorage3D() for ASTC. @param see OpenGL ES @return nothing */
void astcTexStorage3D(GLenum target, GLsizei levels, GLenum format, GLsizei width, GLsizei height,
                      GLsizei depth);

} // namespace gles
} // namespace android
