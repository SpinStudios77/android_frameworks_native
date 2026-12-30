/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * glBlitFramebuffer() of the Adreno 3xx driver only makes a note; the GPU copies later. If the app
 * gives the source texture new content in the meantime (glTexSubImage2D() etc.), the driver doesn't
 * see that the old one is still needed and writes over it. Emulators and players that upload each
 * picture into the same texture show torn or wrong ones then, and an app that fills an atlas
 * through one small texture gets the last tile everywhere. Copies made with a shader or
 * glCopyTexSubImage2D() are in order, so only uploads after a blit have to wait.
 */

#pragma once

#include <GLES3/gl3.h>

namespace android {
namespace gles {

/** @brief Remembers the texture that the blit just made has read. @return nothing */
void noteBlitSource();

/**
 * @brief  Waits for the GPU if a blit may still read the texture that is about to change.
 * @param  target the texture's target, as for glTexImage2D() or glTexImage3D()
 * @return nothing
 */
void awaitBlits(GLenum target);

} // namespace gles
} // namespace android
