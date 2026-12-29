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

#include "egl_damage.h"

#include <log/log.h>
#include <string.h>
#include <system/window.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include "../hooks.h"
#include "egl_object.h"
#include "egldefs.h"

namespace android {

extern void setGLHooksThreadSpecific(gl_hooks_t const* value);

namespace {

constexpr EGLint kMostRects = 16; // more go to the driver directly; Android has one

/** What a thread holds back. Plain data, so that threads need no clean-up. */
struct HeldDamage {
    EGLDisplay display;
    EGLSurface surface;
    EGLint rects[kMostRects * 4];
    EGLint count;            // 0 = nothing is held back
    GLuint drawFramebuffer;  // framebuffer object that is drawn into, 0 = the window
    GLuint readFramebuffer;  // the same for reading
    EGLSurface agedSurface;  // the app has asked for the age of this surface's buffer
    bool newBuffer;          // the answer was 0: everything has to be drawn
};

thread_local HeldDamage tHeld;
gl_hooks_t gHooksDamage; // the second table

/** @return the normal table of functions */
gl_hooks_t const& driverHooks() {
    return *gEGLImpl.hooks[egl_connection_t::GLESv2_INDEX];
}

/** Passes the area on to the driver and changes back to the normal table. */
void tellDriver() {
    HeldDamage& held = tHeld;
    const EGLint count = held.count;
    held.count = 0;
    setGLHooksThreadSpecific(&driverHooks());
    if (!gEGLImpl.egl.eglSetDamageRegionKHR(held.display, held.surface, held.rects, count)) {
        // Nobody can deal with the error now, so it shouldn't stay for the next eglGetError().
        ALOGW("the driver refused the damage region: %#x", gEGLImpl.egl.eglGetError());
    }
}

/** Which framebuffer a function works with. */
enum class Touches { DRAW, READ, BOTH };

/**
 * Stand-in for a function in the second table: passes the area on first if the function touches
 * the window's buffer.
 */
template <auto kFunction, Touches kTouches>
struct StandIn;

template <typename Result, typename... Arguments, Result (*gl_hooks_t::gl_t::*kFunction)(Arguments...),
          Touches kTouches>
struct StandIn<kFunction, kTouches> {
    /**
     * @param arguments those of the function
     * @return what the driver's function returns
     */
    static Result call(Arguments... arguments) {
        const HeldDamage& held = tHeld;
        if (held.count > 0 &&
            ((kTouches != Touches::READ && held.drawFramebuffer == 0) ||
             (kTouches != Touches::DRAW && held.readFramebuffer == 0))) {
            tellDriver();
        }
        return (driverHooks().gl.*kFunction)(arguments...);
    }
};

/**
 * Notes which framebuffer is bound.
 * @param target for drawing, reading or both
 * @param framebuffer name of the framebuffer object, 0 = the window
 */
void noteFramebuffer(GLenum target, GLuint framebuffer) {
    if (target != GL_READ_FRAMEBUFFER) tHeld.drawFramebuffer = framebuffer;
    if (target != GL_DRAW_FRAMEBUFFER) tHeld.readFramebuffer = framebuffer;
}

/** Stand-in for glBindFramebuffer(), same parameters. */
void bindFramebuffer(GLenum target, GLuint framebuffer) {
    noteFramebuffer(target, framebuffer);
    driverHooks().gl.glBindFramebuffer(target, framebuffer);
}

/** Stand-in for glBindFramebufferOES(), same parameters. */
void bindFramebufferOES(GLenum target, GLuint framebuffer) {
    noteFramebuffer(target, framebuffer);
    driverHooks().gl.glBindFramebufferOES(target, framebuffer);
}

/**
 * Notes that a deleted framebuffer object isn't bound any more.
 * @param n number of names
 * @param framebuffers the names
 */
void noteDeleted(GLsizei n, const GLuint* framebuffers) {
    HeldDamage& held = tHeld;
    for (GLsizei i = 0; i < n; i++) {
        if (framebuffers[i] == held.drawFramebuffer) held.drawFramebuffer = 0;
        if (framebuffers[i] == held.readFramebuffer) held.readFramebuffer = 0;
    }
}

/** Stand-in for glDeleteFramebuffers(), same parameters. */
void deleteFramebuffers(GLsizei n, const GLuint* framebuffers) {
    noteDeleted(n, framebuffers);
    driverHooks().gl.glDeleteFramebuffers(n, framebuffers);
}

/** Stand-in for glDeleteFramebuffersOES(), same parameters. */
void deleteFramebuffersOES(GLsizei n, const GLuint* framebuffers) {
    noteDeleted(n, framebuffers);
    driverHooks().gl.glDeleteFramebuffersOES(n, framebuffers);
}

/** Fills the second table: the driver's functions, but stand-ins for all that touch a framebuffer. */
void prepareSecondTable() {
    gl_hooks_t::gl_t& gl = gHooksDamage.gl;
    gl = driverHooks().gl;
    gl.glBindFramebuffer = bindFramebuffer;
    gl.glBindFramebufferOES = bindFramebufferOES;
    gl.glDeleteFramebuffers = deleteFramebuffers;
    gl.glDeleteFramebuffersOES = deleteFramebuffersOES;
#define STAND_IN(_touches, _api) \
    gl._api = StandIn<&gl_hooks_t::gl_t::_api, Touches::_touches>::call;
    STAND_IN(BOTH, glBlitFramebuffer)
    STAND_IN(BOTH, glBlitFramebufferANGLE)
    STAND_IN(BOTH, glBlitFramebufferNV)
    STAND_IN(DRAW, glClear)
    STAND_IN(DRAW, glClearBufferfi)
    STAND_IN(DRAW, glClearBufferfv)
    STAND_IN(DRAW, glClearBufferiv)
    STAND_IN(DRAW, glClearBufferuiv)
    STAND_IN(READ, glCopyTexImage2D)
    STAND_IN(READ, glCopyTexSubImage2D)
    STAND_IN(READ, glCopyTexSubImage3D)
    STAND_IN(READ, glCopyTexSubImage3DOES)
    STAND_IN(BOTH, glDiscardFramebufferEXT)
    STAND_IN(DRAW, glDrawArrays)
    STAND_IN(DRAW, glDrawArraysIndirect)
    STAND_IN(DRAW, glDrawArraysInstanced)
    STAND_IN(DRAW, glDrawArraysInstancedANGLE)
    STAND_IN(DRAW, glDrawArraysInstancedBaseInstanceEXT)
    STAND_IN(DRAW, glDrawArraysInstancedEXT)
    STAND_IN(DRAW, glDrawArraysInstancedNV)
    STAND_IN(DRAW, glDrawElements)
    STAND_IN(DRAW, glDrawElementsBaseVertex)
    STAND_IN(DRAW, glDrawElementsBaseVertexEXT)
    STAND_IN(DRAW, glDrawElementsBaseVertexOES)
    STAND_IN(DRAW, glDrawElementsIndirect)
    STAND_IN(DRAW, glDrawElementsInstanced)
    STAND_IN(DRAW, glDrawElementsInstancedANGLE)
    STAND_IN(DRAW, glDrawElementsInstancedBaseInstanceEXT)
    STAND_IN(DRAW, glDrawElementsInstancedBaseVertex)
    STAND_IN(DRAW, glDrawElementsInstancedBaseVertexBaseInstanceEXT)
    STAND_IN(DRAW, glDrawElementsInstancedBaseVertexEXT)
    STAND_IN(DRAW, glDrawElementsInstancedBaseVertexOES)
    STAND_IN(DRAW, glDrawElementsInstancedEXT)
    STAND_IN(DRAW, glDrawElementsInstancedNV)
    STAND_IN(DRAW, glDrawRangeElements)
    STAND_IN(DRAW, glDrawRangeElementsBaseVertex)
    STAND_IN(DRAW, glDrawRangeElementsBaseVertexEXT)
    STAND_IN(DRAW, glDrawRangeElementsBaseVertexOES)
    STAND_IN(DRAW, glDrawTransformFeedbackEXT)
    STAND_IN(DRAW, glDrawTransformFeedbackInstancedEXT)
    STAND_IN(BOTH, glInvalidateFramebuffer)
    STAND_IN(BOTH, glInvalidateSubFramebuffer)
    STAND_IN(DRAW, glMultiDrawArraysEXT)
    STAND_IN(DRAW, glMultiDrawArraysIndirectEXT)
    STAND_IN(DRAW, glMultiDrawElementsBaseVertexEXT)
    STAND_IN(DRAW, glMultiDrawElementsEXT)
    STAND_IN(DRAW, glMultiDrawElementsIndirectEXT)
    STAND_IN(READ, glReadPixels)
    STAND_IN(READ, glReadnPixels)
    STAND_IN(READ, glReadnPixelsEXT)
    STAND_IN(READ, glReadnPixelsKHR)
#undef STAND_IN
}

/**
 * Prepares the second table if the driver needs all this. Requires a current context.
 * @return whether the driver forgets areas
 */
bool driverForgetsDamage() {
    static std::once_flag once;
    static bool forgets = false;
    std::call_once(once, [] {
        const char* renderer = reinterpret_cast<const char*>(driverHooks().gl.glGetString(GL_RENDERER));
        forgets = renderer != nullptr && strncmp(renderer, "Adreno (TM) 3", 13) == 0;
        if (forgets) prepareSecondTable();
    });
    return forgets;
}

/** What is known about a window whose buffers are fetched here. */
struct WatchedWindow {
    // the window's own functions
    decltype(ANativeWindow::dequeueBuffer) dequeue;
    decltype(ANativeWindow::queueBuffer) queue;
    decltype(ANativeWindow::cancelBuffer) cancel;
    ANativeWindowBuffer* buffer; // fetched, but the driver hasn't asked for it yet; or null
    int fence;                   // of that buffer
    bool driverHasBuffer;        // for the next frame
    int width, height;           // of the driver's buffer
    int oddWidth, oddHeight;     // size of the window for which a buffer of another size came
};

std::mutex gWatchedLock;
std::unordered_map<ANativeWindow*, WatchedWindow> gWatched;

/**
 * Stands in for a window's function to fetch a buffer: gives the driver the one that has been fetched
 * for the age, or a new one. Parameters and result as ANativeWindow::dequeueBuffer.
 */
int dequeueForDriver(ANativeWindow* window, ANativeWindowBuffer** buffer, int* fence) {
    decltype(ANativeWindow::dequeueBuffer) dequeue;
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        WatchedWindow& known = gWatched[window];
        known.driverHasBuffer = true;
        if (known.buffer != nullptr) {
            *buffer = known.buffer;
            *fence = known.fence;
            known.width = known.buffer->width;
            known.height = known.buffer->height;
            known.buffer = nullptr;
            return 0;
        }
        dequeue = known.dequeue;
    }
    const int result = dequeue(window, buffer, fence);
    std::lock_guard<std::mutex> lock(gWatchedLock);
    WatchedWindow& known = gWatched[window];
    if (result == 0) {
        known.width = (*buffer)->width;
        known.height = (*buffer)->height;
    } else {
        known.driverHasBuffer = false;
    }
    return result;
}

/** Stands in for a window's function to hand over a frame, as ANativeWindow::queueBuffer. */
int queueForDriver(ANativeWindow* window, ANativeWindowBuffer* buffer, int fence) {
    decltype(ANativeWindow::queueBuffer) queue;
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        WatchedWindow& known = gWatched[window];
        known.driverHasBuffer = false;
        queue = known.queue;
    }
    return queue(window, buffer, fence);
}

/** Stands in for a window's function to give back a buffer, as ANativeWindow::cancelBuffer. */
int cancelForDriver(ANativeWindow* window, ANativeWindowBuffer* buffer, int fence) {
    decltype(ANativeWindow::cancelBuffer) cancel;
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        WatchedWindow& known = gWatched[window];
        known.driverHasBuffer = false;
        cancel = known.cancel;
    }
    return cancel(window, buffer, fence);
}

/**
 * Gives a buffer back that was fetched here, if there is one. The driver then fetches one itself.
 * @param window the window
 */
void giveBack(ANativeWindow* window) {
    WatchedWindow old = {};
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        const auto found = gWatched.find(window);
        if (found == gWatched.end() || found->second.buffer == nullptr) return;
        old = found->second;
        found->second.buffer = nullptr;
    }
    old.cancel(window, old.buffer, old.fence);
}

/**
 * Asks whether the pictures of a window are drawn turned, as in landscape on a portrait screen. The driver
 * turns everything itself then, but not the area for eglSetDamageRegionKHR(): it cuts that to the size of
 * the turned buffer. The right part of the window stayed black.
 * @param window the window
 * @return whether it is turned; also if nobody knows
 */
bool isTurned(ANativeWindow* window) {
    int hint = 0;
    return window->query(window, NATIVE_WINDOW_TRANSFORM_HINT, &hint) != 0 || hint != 0;
}

/**
 * Makes sure that the buffer for the next frame has been fetched, by the driver or here. The driver
 * does it when the frame is handed over, but also when the app has used the GPU between two frames.
 * @param window the window
 * @return whether there is one of the window's size, so that its age says something
 */
bool fetchBuffer(ANativeWindow* window) {
    int width = 0, height = 0;
    if (window->query(window, NATIVE_WINDOW_WIDTH, &width) != 0 ||
        window->query(window, NATIVE_WINDOW_HEIGHT, &height) != 0) {
        return false;
    }
    decltype(ANativeWindow::dequeueBuffer) dequeue;
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        if (window->dequeueBuffer != dequeueForDriver) {
            gWatched[window] = {.dequeue = window->dequeueBuffer,
                                .queue = window->queueBuffer,
                                .cancel = window->cancelBuffer,
                                .buffer = nullptr,
                                .fence = -1,
                                .driverHasBuffer = false};
            window->dequeueBuffer = dequeueForDriver;
            window->queueBuffer = queueForDriver;
            window->cancelBuffer = cancelForDriver;
            // The driver may have fetched one before, nobody knows: say so for this frame.
            return false;
        }
        const WatchedWindow& known = gWatched[window];
        if (known.driverHasBuffer) return known.width == width && known.height == height;
        // The app or the driver wants buffers of another size than the window's: leave that to them.
        if (known.buffer == nullptr && known.oddWidth == width && known.oddHeight == height) return false;
        dequeue = known.buffer == nullptr ? known.dequeue : nullptr;
    }
    ANativeWindowBuffer* buffer = nullptr;
    int fence = -1;
    if (dequeue != nullptr && dequeue(window, &buffer, &fence) != 0) return false; // the driver will notice it, too
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        WatchedWindow& known = gWatched[window];
        if (dequeue != nullptr) {
            known.buffer = buffer;
            known.fence = fence;
        }
        if (known.buffer->width == width && known.buffer->height == height) {
            known.oddWidth = known.oddHeight = 0;
            return true;
        }
        if (dequeue != nullptr) {
            known.oddWidth = width;
            known.oddHeight = height;
        }
    }
    // It waited while the window got another size, or the driver hasn't asked for the new size yet.
    giveBack(window);
    return false;
}

/** Changes to the second table. The context has to be current. */
void useSecondTable() {
    GLint framebuffer = 0;
    driverHooks().gl.glGetIntegerv(GL_FRAMEBUFFER_BINDING, &framebuffer);
    tHeld.drawFramebuffer = tHeld.readFramebuffer = static_cast<GLuint>(framebuffer);
    setGLHooksThreadSpecific(&gHooksDamage);
}

} // namespace

EGLint noteBufferAgeAsked(egl_surface_t* surface, const egl_context_t* context, EGLint driverAge) {
    tHeld.agedSurface = surface->surface;
    tHeld.newBuffer = false;
    ANativeWindow* const window = surface->getNativeWindow();
    if (window == nullptr || context == nullptr ||
        context->version != egl_connection_t::GLESv2_INDEX || !driverForgetsDamage()) {
        return driverAge;
    }
    int age = 0;
    if (isTurned(window)) {
        giveBack(window);
    } else if (!fetchBuffer(window) || window->query(window, NATIVE_WINDOW_BUFFER_AGE, &age) != 0) {
        age = 0;
    }
    tHeld.newBuffer = age == 0;
    return age;
}

bool holdDamage(EGLDisplay display, EGLSurface surface, const egl_context_t* context,
                bool isCurrent, const EGLint* rects, EGLint count) {
    HeldDamage& held = tHeld;
    if (!isCurrent || context == nullptr || context->version != egl_connection_t::GLESv2_INDEX ||
        rects == nullptr || count < 1 || count > kMostRects || held.agedSurface != surface ||
        !driverForgetsDamage()) {
        return false;
    }
    held.agedSurface = EGL_NO_SURFACE; // once per frame; the driver answers a second call
    /*
     * Everything has to be drawn, so there is no area to tell. The driver must not hear of it either: it
     * would cut the area if the window is turned, see isTurned(), or has just got another size.
     */
    if (held.newBuffer) return true;
    held.display = display;
    held.surface = surface;
    std::copy_n(rects, count * 4, held.rects);
    held.count = count;
    useSecondTable();
    return true;
}

void resumeHeldDamage(EGLSurface surface, const egl_context_t* context) {
    if (tHeld.count > 0 && tHeld.surface == surface &&
        context->version == egl_connection_t::GLESv2_INDEX) {
        useSecondTable();
    }
}

void finishHeldDamage(EGLSurface surface) {
    if (tHeld.count > 0 && tHeld.surface == surface) tellDriver();
    tHeld.agedSurface = EGL_NO_SURFACE;
}

void forgetSurface(egl_surface_t* surface) {
    HeldDamage& held = tHeld;
    if (held.agedSurface == surface->surface) held.agedSurface = EGL_NO_SURFACE;
    if (held.count > 0 && held.surface == surface->surface) {
        held.count = 0;
        if (getGlThreadSpecific() == &gHooksDamage) setGLHooksThreadSpecific(&driverHooks());
    }
    if (surface->getNativeWindow() != nullptr) forgetWindow(surface->getNativeWindow());
}

void forgetWindow(ANativeWindow* window) {
    WatchedWindow known = {};
    {
        std::lock_guard<std::mutex> lock(gWatchedLock);
        const auto found = gWatched.find(window);
        if (found == gWatched.end()) return;
        known = found->second;
        if (window->dequeueBuffer == dequeueForDriver) {
            window->dequeueBuffer = known.dequeue;
            window->queueBuffer = known.queue;
            window->cancelBuffer = known.cancel;
        }
        gWatched.erase(found);
    }
    if (known.buffer != nullptr) window->cancelBuffer(window, known.buffer, known.fence);
}

void setDamageExtensionHook(int slot, __eglMustCastToProperFunctionPointerType function) {
    gHooksDamage.ext.extensions[slot] = function;
}

} // namespace android