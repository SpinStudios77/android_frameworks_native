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

#include <EGL/egl.h>
#include <system/window.h>

namespace android {

class egl_context_t;
class egl_surface_t;

/**
 * Holds back the area of eglSetDamageRegionKHR() until the app draws into its window.
 *
 * The Adreno 3xx driver forgets the area if the app draws into a framebuffer object first. It then
 * doesn't load the old content of the window's buffer, and everything outside of the area is lost.
 * Android draws half transparent views and shadows that way, so apps could only repaint their whole
 * window for every frame. If the driver gets the area right before the first drawing into the
 * window, it works in every order.
 *
 * While an area is held back, the thread calls OpenGL through a second table of functions. The first
 * one that touches the window's buffer passes the area on and changes back to the normal table, so
 * that nothing gets slower otherwise.
 *
 * All functions are about the calling thread. Displays and surfaces are those of the driver.
 */

/**
 * Notes that the app has asked for the age of the buffer (without that an area is an error), and
 * corrects the answer of the driver.
 *
 * The Adreno 3xx driver normally fetches the buffer for a frame only when the frame is handed over.
 * What it answers before is the age of the buffer of the last frame. That is wrong whenever the
 * buffers don't take turns evenly, e.g. for the first frames of a window: the app then believes that
 * a new, empty buffer has the content of its last frame. So fetch the buffer here if the driver
 * hasn't, ask the window for its age, and give the buffer to the driver when it wants one.
 * @param surface the surface that is asked about
 * @param context current context of the thread or null
 * @param driverAge answer of the driver
 * @return the true age, 0 = the content isn't known
 */
EGLint noteBufferAgeAsked(egl_surface_t* surface, const egl_context_t* context, EGLint driverAge);

/**
 * Takes the area instead of the driver, if this driver needs that and the call is valid.
 * @param display display
 * @param surface surface that the area is for
 * @param context current context of the thread or null
 * @param isCurrent whether the surface is the one that the context draws into
 * @param rects rectangles: left, bottom, width, height
 * @param count number of rectangles
 * @return whether it is held back now; if not, the driver has to get it at once
 */
bool holdDamage(EGLDisplay display, EGLSurface surface, const egl_context_t* context,
                bool isCurrent, const EGLint* rects, EGLint count);

/**
 * To be called after a change of the thread's current context or surface, when the normal table of
 * functions is in place: goes on holding the area if it belongs to the new surface.
 * @param surface surface that is drawn into now
 * @param context the new context
 */
void resumeHeldDamage(EGLSurface surface, const egl_context_t* context);

/**
 * To be called before a frame is handed over: passes on what is still held back for this surface,
 * and requires the app to ask for the age again.
 * @param surface the surface
 */
void finishHeldDamage(EGLSurface surface);

/**
 * Forgets everything about a surface that has been destroyed and gives back a fetched buffer.
 * @param surface the surface, still connected to its window
 */
void forgetSurface(egl_surface_t* surface);

/**
 * Gives back a buffer that has been fetched for a window, and the window its own function.
 * @param window the window, before it is disconnected
 */
void forgetWindow(ANativeWindow* window);

/**
 * Puts a function of an OpenGL extension into the second table, too.
 * @param slot its place
 * @param function its address
 */
void setDamageExtensionHook(int slot, __eglMustCastToProperFunctionPointerType function);

} // namespace android