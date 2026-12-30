/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#include "blit_order.h"

#include <EGL/egl.h>

#include <algorithm>
#include <atomic>

extern "C" void __glGetIntegerv(GLenum pname, GLint* data);

namespace android {
namespace gles {

namespace {

/** A texture that a blit has read, and the context that asked for it. */
struct Source {
    EGLContext context;
    GLuint texture;
};

constexpr unsigned kMost = 16;

/** The last ones of this thread. A texture shared with other threads needs a fence of the app anyway. */
thread_local Source gSources[kMost];
thread_local unsigned gCount = 0;

/** Most programs never blit; they shouldn't have to look at the above. */
std::atomic<bool> gAny{false};

} // namespace

void noteBlitSource() {
    GLint framebuffer = 0, buffer = GL_NONE, type = GL_NONE, texture = 0;
    __glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &framebuffer);
    if (!framebuffer) return; // a window
    __glGetIntegerv(GL_READ_BUFFER, &buffer);
    if (buffer == GL_NONE) return;
    glGetFramebufferAttachmentParameteriv(GL_READ_FRAMEBUFFER, buffer,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &type);
    if (type != GL_TEXTURE) return; // nobody can upload into a renderbuffer
    glGetFramebufferAttachmentParameteriv(GL_READ_FRAMEBUFFER, buffer,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &texture);

    const EGLContext context = eglGetCurrentContext();
    const Source source{context, static_cast<GLuint>(texture)};
    const auto same = [&](const Source& s) {
        return s.context == source.context && s.texture == source.texture;
    };
    if (std::any_of(gSources, gSources + gCount, same)) return;
    if (gCount == kMost) {
        std::move(gSources + 1, gSources + kMost, gSources); // the oldest is done by now
        gCount--;
    }
    gSources[gCount++] = source;
    gAny.store(true, std::memory_order_relaxed);
}

void awaitBlits(GLenum target) {
    if (!gAny.load(std::memory_order_relaxed) || !gCount) return;
    GLenum binding;
    switch (target) {
        case GL_TEXTURE_2D:
            binding = GL_TEXTURE_BINDING_2D;
            break;
        case GL_TEXTURE_2D_ARRAY:
            binding = GL_TEXTURE_BINDING_2D_ARRAY;
            break;
        case GL_TEXTURE_3D:
            binding = GL_TEXTURE_BINDING_3D;
            break;
        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            binding = GL_TEXTURE_BINDING_CUBE_MAP;
            break;
        default:
            return;
    }
    GLint texture = 0;
    __glGetIntegerv(binding, &texture);
    const EGLContext context = eglGetCurrentContext();
    const auto wanted = [&](const Source& s) {
        return s.context == context && s.texture == static_cast<GLuint>(texture);
    };
    if (!texture || std::none_of(gSources, gSources + gCount, wanted)) return;

    if (const GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)) {
        glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000);
        glDeleteSync(fence);
    } else {
        glFinish();
    }
    /* All earlier blits of this context are done, too. */
    gCount = std::remove_if(gSources, gSources + gCount,
                            [&](const Source& s) { return s.context == context; }) -
            gSources;
}

} // namespace gles
} // namespace android
