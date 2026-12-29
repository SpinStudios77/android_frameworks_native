/*
 ** Copyright 2007, The Android Open Source Project
 **
 ** Licensed under the Apache License, Version 2.0 (the "License");
 ** you may not use this file except in compliance with the License.
 ** You may obtain a copy of the License at
 **
 **     http://www.apache.org/licenses/LICENSE-2.0
 **
 ** Unless required by applicable law or agreed to in writing, software
 ** distributed under the License is distributed on an "AS IS" BASIS,
 ** WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 ** See the License for the specific language governing permissions and
 ** limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "egl_damage.h"
#include "egl_object.h"

#include <GLES2/gl2ext.h>
#include <cutils/properties.h>
#include <errno.h>
#include <fcntl.h>
#include <private/android_filesystem_config.h>
#include <pthread.h>
#include <string.h>
#include <system/window.h>
#include <time.h>
#include <unistd.h>
#include <utils/Timers.h>
#include <utils/Trace.h>

#include <algorithm>
#include <sstream>

namespace android {

egl_object_t::egl_object_t(egl_display_t* disp) : display(disp), count(1) {
    // NOTE: this does an implicit incRef
    display->addObject(this);
}

egl_object_t::~egl_object_t() {}

void egl_object_t::terminate() {
    // this marks the object as "terminated"
    display->removeObject(this);
    if (decRef() == 1) {
        // shouldn't happen because this is called from LocalRef
        ALOGE("egl_object_t::terminate() removed the last reference!");
    }
}

void egl_object_t::destroy() {
    if (decRef() == 1) {
        delete this;
    }
}

bool egl_object_t::get(egl_display_t const* display, egl_object_t* object) {
    // used by LocalRef, this does an incRef() atomically with
    // checking that the object is valid.
    return display->getObject(object);
}

egl_surface_t::egl_surface_t(egl_display_t* dpy, EGLConfig config, EGLNativeWindowType win,
                             EGLSurface surface, EGLint colorSpace, egl_connection_t const* cnx)
      : egl_object_t(dpy),
        surface(surface),
        config(config),
        win(win),
        cnx(cnx),
        connected(true),
        colorSpace(colorSpace),
        egl_smpte2086_dirty(false),
        egl_cta861_3_dirty(false) {
    egl_smpte2086_metadata.displayPrimaryRed = {EGL_DONT_CARE, EGL_DONT_CARE};
    egl_smpte2086_metadata.displayPrimaryGreen = {EGL_DONT_CARE, EGL_DONT_CARE};
    egl_smpte2086_metadata.displayPrimaryBlue = {EGL_DONT_CARE, EGL_DONT_CARE};
    egl_smpte2086_metadata.whitePoint = {EGL_DONT_CARE, EGL_DONT_CARE};
    egl_smpte2086_metadata.maxLuminance = EGL_DONT_CARE;
    egl_smpte2086_metadata.minLuminance = EGL_DONT_CARE;
    egl_cta861_3_metadata.maxFrameAverageLightLevel = EGL_DONT_CARE;
    egl_cta861_3_metadata.maxContentLightLevel = EGL_DONT_CARE;

    if (win) {
        win->incStrong(this);
    }
}

egl_surface_t::~egl_surface_t() {
    if (win != nullptr) {
        disconnect();
        win->decStrong(this);
    }
}

void egl_surface_t::disconnect() {
    if (win != nullptr && connected) {
        forgetWindow(win);
        // NOTE: When using Vulkan backend, the Vulkan runtime makes all the
        // native_window_* calls, so don't do them here.
        if (!cnx->angleLoaded) {
            native_window_set_buffers_format(win, 0);
            if (native_window_api_disconnect(win, NATIVE_WINDOW_API_EGL)) {
                ALOGW("EGLNativeWindowType %p disconnect failed", win);
            }
        }
        connected = false;
    }
}

bool egl_surface_t::shouldCatchUp(nsecs_t handedOver, nsecs_t interval) {
    uint64_t next = 0;
    if (native_window_get_next_frame_id(win, &next) != 0 || next <= kKnownFrames) return false;
    const uint64_t id = next - 1, old = id - kTimesDelay;
    knownIds[id % kKnownFrames] = id;
    knownTimes[id % kKnownFrames] = handedOver;
    ++framesSinceCatchUp;
    if (knownIds[old % kKnownFrames] != old) return false;

    nsecs_t taken = NATIVE_WINDOW_TIMESTAMP_PENDING;
    if (native_window_get_frame_timestamps(win, old, nullptr, nullptr, &taken, nullptr, nullptr,
                                           nullptr, nullptr, nullptr, nullptr) != 0 ||
        taken < 0) {
        return false;
    }
    if (taken - knownTimes[old % kKnownFrames] <= interval + ms2ns(1)) {
        framesBehind = 0;
        if (framesSinceCatchUp > kLongestCatchUpPause) catchUpPause = kFirstCatchUpPause;
        return false;
    }
    if (++framesBehind < kFramesBehind || framesSinceCatchUp < catchUpPause) return false;
    // If the graphics chip needs that long, catching up doesn't last. Then try it less and less.
    catchUpPause = std::min(catchUpPause * 2, kLongestCatchUpPause);
    framesBehind = framesSinceCatchUp = 0;
    return true;
}

void egl_surface_t::delayNextFrame() {
    const nsecs_t now = systemTime();
    if (now - frameStart > ms2ns(100)) { // start, pause or loading
        frames = 0;
        frameDeadline = 0;
        framesBehind = framesSinceCatchUp = 0;
        catchUpPause = kFirstCatchUpPause;
    }
    if (frames % 256 == 0) {
        // Android's own drawing (HWUI) has this thread and follows the display's rhythm already.
        char thread[16] = "";
        pthread_getname_np(pthread_self(), thread, sizeof(thread));
        delayAllowed = win && getuid() >= AID_APP_START && strcmp(thread, "RenderThread") != 0 &&
                property_get_bool("debug.egl.delay_frames", true);
        if (delayAllowed && frames == 0) native_window_enable_frame_timestamps(win, true);
    }
    if (delayAllowed) {
        int waited = 0; // for a free buffer, in us
        win->query(win, NATIVE_WINDOW_LAST_DEQUEUE_DURATION, &waited);
        workTimes[frames % kWorkFrames] = now - frameStart - us2ns(waited);

        if (frameDeadline && now > frameDeadline) {
            framesInTime = 0;
            spareTime = std::min(spareTime + kMoreSpareTime, kMostSpareTime);
        } else if (++framesInTime % 600 == 0) {
            spareTime = std::max(spareTime - kMoreSpareTime, kSpareTime);
        }
        frameDeadline = 0;

        nsecs_t deadline, interval, latency;
        if (frames >= kWorkFrames &&
            native_window_get_compositor_timing(win, &deadline, &interval, &latency) == 0) {
            const nsecs_t work = *std::max_element(workTimes, workTimes + kWorkFrames) + spareTime;
            // This frame is collected at the deadline, the next one a round later.
            nsecs_t start = deadline + interval - work;
            if (interval > 0 && work < interval && shouldCatchUp(now - us2ns(waited), interval)) {
                start += interval;
            }
            if (interval > 0 && work < interval && start - now > ms2ns(1) &&
                start - now < interval * 3) {
                ATRACE_NAME("delayNextFrame");
                const timespec until = {.tv_sec = static_cast<time_t>(start / 1'000'000'000),
                                        .tv_nsec = static_cast<long>(start % 1'000'000'000)};
                while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr) == EINTR) {
                }
                frameDeadline = start + work;
            }
        }
    }
    frames++;
    frameStart = systemTime();
}

EGLBoolean egl_surface_t::setSmpte2086Attribute(EGLint attribute, EGLint value) {
    switch (attribute) {
        case EGL_SMPTE2086_DISPLAY_PRIMARY_RX_EXT:
            egl_smpte2086_metadata.displayPrimaryRed.x = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_RY_EXT:
            egl_smpte2086_metadata.displayPrimaryRed.y = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_GX_EXT:
            egl_smpte2086_metadata.displayPrimaryGreen.x = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_GY_EXT:
            egl_smpte2086_metadata.displayPrimaryGreen.y = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_BX_EXT:
            egl_smpte2086_metadata.displayPrimaryBlue.x = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_BY_EXT:
            egl_smpte2086_metadata.displayPrimaryBlue.y = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_WHITE_POINT_X_EXT:
            egl_smpte2086_metadata.whitePoint.x = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_WHITE_POINT_Y_EXT:
            egl_smpte2086_metadata.whitePoint.y = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_MAX_LUMINANCE_EXT:
            egl_smpte2086_metadata.maxLuminance = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
        case EGL_SMPTE2086_MIN_LUMINANCE_EXT:
            egl_smpte2086_metadata.minLuminance = value;
            egl_smpte2086_dirty = true;
            return EGL_TRUE;
    }
    return EGL_FALSE;
}

EGLBoolean egl_surface_t::setCta8613Attribute(EGLint attribute, EGLint value) {
    switch (attribute) {
        case EGL_CTA861_3_MAX_CONTENT_LIGHT_LEVEL_EXT:
            egl_cta861_3_metadata.maxContentLightLevel = value;
            egl_cta861_3_dirty = true;
            return EGL_TRUE;
        case EGL_CTA861_3_MAX_FRAME_AVERAGE_LEVEL_EXT:
            egl_cta861_3_metadata.maxFrameAverageLightLevel = value;
            egl_cta861_3_dirty = true;
            return EGL_TRUE;
    }
    return EGL_FALSE;
}

EGLBoolean egl_surface_t::getSmpte2086Metadata(android_smpte2086_metadata& metadata) const {
    if (!egl_smpte2086_dirty) return EGL_FALSE;
    if (egl_smpte2086_metadata.displayPrimaryRed.x == EGL_DONT_CARE ||
        egl_smpte2086_metadata.displayPrimaryRed.y == EGL_DONT_CARE ||
        egl_smpte2086_metadata.displayPrimaryGreen.x == EGL_DONT_CARE ||
        egl_smpte2086_metadata.displayPrimaryGreen.y == EGL_DONT_CARE ||
        egl_smpte2086_metadata.displayPrimaryBlue.x == EGL_DONT_CARE ||
        egl_smpte2086_metadata.displayPrimaryBlue.y == EGL_DONT_CARE ||
        egl_smpte2086_metadata.whitePoint.x == EGL_DONT_CARE ||
        egl_smpte2086_metadata.whitePoint.y == EGL_DONT_CARE ||
        egl_smpte2086_metadata.maxLuminance == EGL_DONT_CARE ||
        egl_smpte2086_metadata.minLuminance == EGL_DONT_CARE) {
        ALOGW("egl_surface_t: incomplete SMPTE 2086 metadata!");
        return EGL_FALSE;
    }

    metadata.displayPrimaryRed.x = static_cast<float>(egl_smpte2086_metadata.displayPrimaryRed.x) /
            EGL_METADATA_SCALING_EXT;
    metadata.displayPrimaryRed.y = static_cast<float>(egl_smpte2086_metadata.displayPrimaryRed.y) /
            EGL_METADATA_SCALING_EXT;
    metadata.displayPrimaryGreen.x =
            static_cast<float>(egl_smpte2086_metadata.displayPrimaryGreen.x) /
            EGL_METADATA_SCALING_EXT;
    metadata.displayPrimaryGreen.y =
            static_cast<float>(egl_smpte2086_metadata.displayPrimaryGreen.y) /
            EGL_METADATA_SCALING_EXT;
    metadata.displayPrimaryBlue.x =
            static_cast<float>(egl_smpte2086_metadata.displayPrimaryBlue.x) /
            EGL_METADATA_SCALING_EXT;
    metadata.displayPrimaryBlue.y =
            static_cast<float>(egl_smpte2086_metadata.displayPrimaryBlue.y) /
            EGL_METADATA_SCALING_EXT;
    metadata.whitePoint.x =
            static_cast<float>(egl_smpte2086_metadata.whitePoint.x) / EGL_METADATA_SCALING_EXT;
    metadata.whitePoint.y =
            static_cast<float>(egl_smpte2086_metadata.whitePoint.y) / EGL_METADATA_SCALING_EXT;
    metadata.maxLuminance =
            static_cast<float>(egl_smpte2086_metadata.maxLuminance) / EGL_METADATA_SCALING_EXT;
    metadata.minLuminance =
            static_cast<float>(egl_smpte2086_metadata.minLuminance) / EGL_METADATA_SCALING_EXT;

    return EGL_TRUE;
}

EGLBoolean egl_surface_t::getCta8613Metadata(android_cta861_3_metadata& metadata) const {
    if (!egl_cta861_3_dirty) return EGL_FALSE;

    if (egl_cta861_3_metadata.maxContentLightLevel == EGL_DONT_CARE ||
        egl_cta861_3_metadata.maxFrameAverageLightLevel == EGL_DONT_CARE) {
        ALOGW("egl_surface_t: incomplete CTA861.3 metadata!");
        return EGL_FALSE;
    }

    metadata.maxContentLightLevel = static_cast<float>(egl_cta861_3_metadata.maxContentLightLevel) /
            EGL_METADATA_SCALING_EXT;
    metadata.maxFrameAverageLightLevel =
            static_cast<float>(egl_cta861_3_metadata.maxFrameAverageLightLevel) /
            EGL_METADATA_SCALING_EXT;

    return EGL_TRUE;
}

EGLBoolean egl_surface_t::getColorSpaceAttribute(EGLint attribute, EGLint* value) const {
    if (attribute == EGL_GL_COLORSPACE_KHR) {
        *value = colorSpace;
        return EGL_TRUE;
    }
    return EGL_FALSE;
}

EGLBoolean egl_surface_t::getSmpte2086Attribute(EGLint attribute, EGLint* value) const {
    switch (attribute) {
        case EGL_SMPTE2086_DISPLAY_PRIMARY_RX_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryRed.x;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_RY_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryRed.y;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_GX_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryGreen.x;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_GY_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryGreen.y;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_BX_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryBlue.x;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_DISPLAY_PRIMARY_BY_EXT:
            *value = egl_smpte2086_metadata.displayPrimaryBlue.y;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_WHITE_POINT_X_EXT:
            *value = egl_smpte2086_metadata.whitePoint.x;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_WHITE_POINT_Y_EXT:
            *value = egl_smpte2086_metadata.whitePoint.y;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_MAX_LUMINANCE_EXT:
            *value = egl_smpte2086_metadata.maxLuminance;
            return EGL_TRUE;
            break;
        case EGL_SMPTE2086_MIN_LUMINANCE_EXT:
            *value = egl_smpte2086_metadata.minLuminance;
            return EGL_TRUE;
            break;
    }
    return EGL_FALSE;
}

EGLBoolean egl_surface_t::getCta8613Attribute(EGLint attribute, EGLint* value) const {
    switch (attribute) {
        case EGL_CTA861_3_MAX_CONTENT_LIGHT_LEVEL_EXT:
            *value = egl_cta861_3_metadata.maxContentLightLevel;
            return EGL_TRUE;
            break;
        case EGL_CTA861_3_MAX_FRAME_AVERAGE_LEVEL_EXT:
            *value = egl_cta861_3_metadata.maxFrameAverageLightLevel;
            return EGL_TRUE;
            break;
    }
    return EGL_FALSE;
}

void egl_surface_t::terminate() {
    disconnect();
    egl_object_t::terminate();
}

egl_context_t::egl_context_t(EGLDisplay dpy, EGLContext context, EGLConfig config,
                             egl_connection_t const* cnx, int version)
      : egl_object_t(get_display(dpy)),
        dpy(dpy),
        context(context),
        config(config),
        read(nullptr),
        draw(nullptr),
        cnx(cnx),
        version(version) {}

void egl_context_t::onLooseCurrent() {
    read = nullptr;
    draw = nullptr;
}

/**
 * @brief  Whether this app shall be able to use ASTC textures if the GPU can't read them. libGLESv2
 *         then converts them to ETC2, see GLES2/astc_emulation.h.
 * @return true for apps, if the device has set debug.gles.astc_emulation. Those that choose between
 *         formats themselves are left out, because the ones that the GPU can read are better for
 *         them: the Play Store, which delivers the textures that fit the device, and browsers.
 */
static bool wantsAstcEmulation() {
#if defined(__ARM_NEON) // the converter is written for it
    static constexpr const char* kChoosers[] = {"com.android.vending", "com.android.chrome",
                                                "org.chromium.", "org.mozilla."};
    if (getuid() % AID_USER_OFFSET < AID_APP_START ||
        !property_get_bool("debug.gles.astc_emulation", false)) {
        return false;
    }
    char name[128] = {};
    const int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        if (read(fd, name, sizeof(name) - 1) < 0) name[0] = 0;
        close(fd);
    }
    for (const char* chooser : kChoosers) {
        if (!strncmp(name, chooser, strlen(chooser))) return false;
    }
    return true;
#else
    return false;
#endif
}

void egl_context_t::onMakeCurrent(EGLSurface draw, EGLSurface read) {
    this->read = read;
    this->draw = draw;

    /*
     * Here we cache the GL_EXTENSIONS string for this context and we
     * add the extensions always handled by the wrapper
     */
    if (!gl_extensions.empty()) return;

    // call the implementation's glGetString(GL_EXTENSIONS)
    const char* exts = (const char*)gEGLImpl.hooks[version]->gl.glGetString(GL_EXTENSIONS);
    if (!exts) {
#ifndef NV_ANDROID_FRAMEWORK_ENHANCEMENTS
        return;
#else
        gEGLImpl.hooks[version]->gl.glGetError();
        exts = "";
#endif
}

    // If this context is sharing with another context, and the other context was reset
    // e.g. due to robustness failure, this context might also be reset and glGetString can
    // return NULL.
    gl_extensions = exts;
    if (gl_extensions.find("GL_EXT_debug_marker") == std::string::npos) {
        gl_extensions.insert(0, "GL_EXT_debug_marker ");
        // eglGetProcAddress could return function pointers to these
        // functions while they actually don't work. Fix them now.
        __eglMustCastToProperFunctionPointerType* f;
        f = (__eglMustCastToProperFunctionPointerType*)&gEGLImpl.hooks[version]
                    ->gl.glInsertEventMarkerEXT;
        if (*f != gl_noop) *f = gl_noop;
        f = (__eglMustCastToProperFunctionPointerType*)&gEGLImpl.hooks[version]
                    ->gl.glPushGroupMarkerEXT;
        if (*f != gl_noop) *f = gl_noop;
        f = (__eglMustCastToProperFunctionPointerType*)&gEGLImpl.hooks[version]
                    ->gl.glPopGroupMarkerEXT;
        if (*f != gl_noop) *f = gl_noop;
    }

    static constexpr char kAstc[] = "GL_KHR_texture_compression_astc_ldr";
    if (version == egl_connection_t::GLESv2_INDEX && gl_extensions.find(kAstc) == std::string::npos) {
        // ETC2 textures, which ASTC ones are converted to, are a part of OpenGL ES 3.0.
        const char* name = (const char*)gEGLImpl.hooks[version]->gl.glGetString(GL_VERSION);
        static const bool wanted = wantsAstcEmulation();
        if (wanted && name && !strncmp(name, "OpenGL ES 3", strlen("OpenGL ES 3"))) {
            if (gl_extensions.back() != ' ') gl_extensions += ' ';
            gl_extensions += kAstc;
            offers_astc = true;
        }
    }

    // tokenize the supported extensions for the glGetStringi() wrapper
    std::stringstream ss;
    std::string str;
    ss << gl_extensions;
    while (ss >> str) {
        tokenized_gl_extensions.push_back(str);
    }
}

}; // namespace android
