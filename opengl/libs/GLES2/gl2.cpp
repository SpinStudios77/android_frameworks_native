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

#include <ctype.h>
#include <errno.h>
#include <string.h>
#include <sys/system_properties.h>
#include <sys/ioctl.h>

#include <atomic>
#include <string>
#include <string_view>

#include <log/log.h>
#include <cutils/properties.h>

#include "../hooks.h"
#include "astc_emulation.h"
#include "blit_order.h"
#include "shader_rewrite.h"
#include "../egl_impl.h"

using namespace android;

// ----------------------------------------------------------------------------
// Actual GL entry-points
// ----------------------------------------------------------------------------

#undef API_ENTRY
#undef CALL_GL_API
#undef CALL_GL_API_INTERNAL_CALL
#undef CALL_GL_API_INTERNAL_SET_RETURN_VALUE
#undef CALL_GL_API_INTERNAL_DO_RETURN
#undef CALL_GL_API_RETURN

#if USE_SLOW_BINDING

    #define API_ENTRY(_api) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                         \
        gl_hooks_t::gl_t const * const _c = &getGlThreadSpecific()->gl;  \
        if (_c) return _c->_api(__VA_ARGS__);

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE return 0;

    // This stays blank, since void functions will implicitly return, and
    // all of the other functions will return 0 based on the previous macro.
    #define CALL_GL_API_INTERNAL_DO_RETURN

#elif defined(__arm__)

    #define GET_TLS(reg) "mrc p15, 0, " #reg ", c13, c0, 3 \n"

    #define API_ENTRY(_api) __attribute__((naked,noinline)) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                 \
        asm volatile(                                            \
            GET_TLS(r12)                                         \
            "ldr   r12, [r12, %[tls]] \n"                        \
            "cmp   r12, #0            \n"                        \
            "ldrne pc,  [r12, %[api]] \n"                        \
            :                                                    \
            : [tls] "J"(TLS_SLOT_OPENGL_API*4),                  \
              [api] "J"(__builtin_offsetof(gl_hooks_t, gl._api)) \
            : "r0", "r1", "r2", "r3", "r12"                      \
        );

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
        asm volatile(                             \
            "mov r0, #0 \n"                       \
            :                                     \
            :                                     \
            : "r0"                                \
        );


    #define CALL_GL_API_INTERNAL_DO_RETURN \
        asm volatile(                      \
            "bx lr \n"                     \
            :                              \
            :                              \
            : "r0"                         \
        );

#elif defined(__aarch64__)

    #define API_ENTRY(_api) __attribute__((naked,noinline)) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                    \
        asm volatile(                                               \
            "mrs x16, tpidr_el0\n"                                  \
            "ldr x16, [x16, %[tls]]\n"                              \
            "cbz x16, 1f\n"                                         \
            "ldr x16, [x16, %[api]]\n"                              \
            "br  x16\n"                                             \
            "1:\n"                                                  \
            :                                                       \
            : [tls] "i" (TLS_SLOT_OPENGL_API * sizeof(void*)),      \
              [api] "i" (__builtin_offsetof(gl_hooks_t, gl._api))   \
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x16" \
        );

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
        asm volatile(                             \
            "mov w0, wzr \n"                      \
            :                                     \
            :                                     \
            : "w0"                                \
        );

    #define CALL_GL_API_INTERNAL_DO_RETURN \
        asm volatile(                      \
            "ret \n"                       \
            :                              \
            :                              \
            :                              \
        );

#elif defined(__i386__)

    #define API_ENTRY(_api) __attribute__((naked,noinline)) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                    \
        __asm__ volatile(                                           \
            "mov %%gs:0, %%eax\n"                                   \
            "mov %P[tls](%%eax), %%eax\n"                           \
            "test %%eax, %%eax\n"                                   \
            "je 1f\n"                                               \
            "jmp *%P[api](%%eax)\n"                                 \
            "1:\n"                                                  \
            :                                                       \
            : [tls] "i" (TLS_SLOT_OPENGL_API*sizeof(void*)),        \
              [api] "i" (__builtin_offsetof(gl_hooks_t, gl._api))   \
            : "cc", "%eax"                                          \
            );

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
        __asm__ volatile(                         \
            "xor %%eax, %%eax\n"                  \
            :                                     \
            :                                     \
            : "%eax"                              \
        );

    #define CALL_GL_API_INTERNAL_DO_RETURN \
        __asm__ volatile(                  \
            "ret\n"                        \
            :                              \
            :                              \
            :                              \
        );

#elif defined(__x86_64__)

    #define API_ENTRY(_api) __attribute__((naked,noinline)) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                    \
        __asm__ volatile(                                           \
            "mov %%fs:0, %%rax\n"                                   \
            "mov %P[tls](%%rax), %%rax\n"                           \
            "test %%rax, %%rax\n"                                   \
            "je 1f\n"                                               \
            "jmp *%P[api](%%rax)\n"                                 \
            "1:\n"                                                  \
            :                                                       \
            : [tls] "i" (TLS_SLOT_OPENGL_API*sizeof(void*)),        \
              [api] "i" (__builtin_offsetof(gl_hooks_t, gl._api))   \
            : "cc", "%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9",   \
              "%xmm0", "%xmm1", "%xmm2", "%xmm3", "%xmm4", "%xmm5", \
              "%xmm6", "%xmm7"                                      \
        );

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
        __asm__ volatile(                         \
            "xor %%eax, %%eax\n"                  \
            :                                     \
            :                                     \
            : "%eax"                              \
        );

    #define CALL_GL_API_INTERNAL_DO_RETURN \
        __asm__ volatile(                  \
            "retq\n"                       \
            :                              \
            :                              \
            :                              \
        );

#elif defined(__riscv)

    #define API_ENTRY(_api) __attribute__((naked,noinline)) _api

    #define CALL_GL_API_INTERNAL_CALL(_api, ...)                 \
        asm volatile(                                            \
            "mv t0, tp\n"                                        \
            "li t1, %[tls]\n"                                    \
            "add t0, t0, t1\n"                                   \
            "ld t0, 0(t0)\n"                                     \
            "beqz t0, 1f\n"                                      \
            "li t1, %[api]\n"                                    \
            "add t0, t0, t1\n"                                   \
            "ld t0, 0(t0)\n"                                     \
            "jalr x0, t0\n"                                      \
            "1:\n"                                               \
            :                                                    \
            : [tls] "i"(TLS_SLOT_OPENGL_API*sizeof(void *)),     \
              [api] "i"(__builtin_offsetof(gl_hooks_t, gl._api)) \
            : "t0", "t1", "t2", "a0", "a1", "a2", "a3", "a4",    \
              "a5", "t6", "t3", "t4", "t5", "t6"                 \
        );

    #define CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
        asm volatile(                             \
            "li a0, 0\n"                          \
            :                                     \
            :                                     \
            : "a0"                                \
        );

    #define CALL_GL_API_INTERNAL_DO_RETURN \
        asm volatile(                      \
            "ret\n"                        \
            :                              \
            :                              \
            :                              \
        );

#endif

#define CALL_GL_API(_api, ...) \
    CALL_GL_API_INTERNAL_CALL(_api, __VA_ARGS__) \
    CALL_GL_API_INTERNAL_DO_RETURN

#define CALL_GL_API_RETURN(_api, ...) \
    CALL_GL_API_INTERNAL_CALL(_api, __VA_ARGS__) \
    CALL_GL_API_INTERNAL_SET_RETURN_VALUE \
    CALL_GL_API_INTERNAL_DO_RETURN

extern "C" {
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "gl2_api.in"
#include "gl2ext_api.in"
#pragma GCC diagnostic warning "-Wunused-parameter"
}

#undef API_ENTRY
#undef CALL_GL_API
#undef CALL_GL_API_INTERNAL_CALL
#undef CALL_GL_API_INTERNAL_SET_RETURN_VALUE
#undef CALL_GL_API_INTERNAL_DO_RETURN
#undef CALL_GL_API_RETURN

/*
 * glGetString() and glGetStringi() are special because we expose some
 * extensions in the wrapper. Also, wrapping glGetXXX() is required because
 * the value returned for GL_NUM_EXTENSIONS may have been altered by the
 * injection of the additional extensions.
 */

extern "C" {
    const GLubyte * __glGetString(GLenum name);
    const GLubyte * __glGetStringi(GLenum name, GLuint index);
    void __glGetBooleanv(GLenum pname, GLboolean * data);
    void __glGetFloatv(GLenum pname, GLfloat * data);
    void __glGetIntegerv(GLenum pname, GLint * data);
    void __glGetInteger64v(GLenum pname, GLint64 * data);
}

const GLubyte * glGetString(GLenum name) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetString(name);
}

const GLubyte * glGetStringi(GLenum name, GLuint index) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetStringi(name, index);
}

void glGetBooleanv(GLenum pname, GLboolean * data) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetBooleanv(pname, data);
}

void glGetFloatv(GLenum pname, GLfloat * data) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetFloatv(pname, data);
}

void glGetIntegerv(GLenum pname, GLint * data) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetIntegerv(pname, data);
}

void glGetInteger64v(GLenum pname, GLint64 * data) {
    egl_connection_t* const cnx = egl_get_connection();
    return cnx->platform.glGetInteger64v(pname, data);
}

/*
 * glGetGraphicsResetStatus() (core, EXT and KHR) is wrapped because the Adreno 3xx
 * driver advertises GL_EXT_robustness but refuses robust contexts
 * (EGL_EXT_create_context_robustness attributes fail with EGL_BAD_ATTRIBUTE). On the
 * plain context apps fall back to, its glGetGraphicsResetStatusEXT() returns garbage
 * (e.g. 0x8cdfc3f). Firefox treats any non-zero value as a GPU reset and kills its
 * WebGL contexts about a second after creating them, which breaks WebGL on every
 * site (and Cloudflare's checks, which need WebGL, loop forever).
 * Only the four values the spec allows are passed through; anything else is
 * reported as GL_NO_ERROR (no reset).
 */

extern "C" {
    GLenum __glGetGraphicsResetStatus(void);
    GLenum __glGetGraphicsResetStatusEXT(void);
    GLenum __glGetGraphicsResetStatusKHR(void);
}

/**
 * @brief Keeps a reset status only if it is one of the values the GL spec defines.
 * @param status value returned by the driver.
 * @return status if it is GL_NO_ERROR, GUILTY, INNOCENT or UNKNOWN_CONTEXT_RESET;
 *         GL_NO_ERROR otherwise.
 */
static GLenum sanitizeResetStatus(GLenum status) {
    switch (status) {
        case GL_NO_ERROR:
        case 0x8253: /* GL_GUILTY_CONTEXT_RESET */
        case 0x8254: /* GL_INNOCENT_CONTEXT_RESET */
        case 0x8255: /* GL_UNKNOWN_CONTEXT_RESET */
            return status;
        default: {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                ALOGW("glGetGraphicsResetStatus: driver returned invalid value 0x%x, "
                      "reporting GL_NO_ERROR", status);
            }
            return GL_NO_ERROR;
        }
    }
}

/**
 * @brief Core glGetGraphicsResetStatus() with the driver's answer sanitized.
 * @return a valid reset status (see sanitizeResetStatus()).
 */
GLenum glGetGraphicsResetStatus(void) {
    return sanitizeResetStatus(__glGetGraphicsResetStatus());
}

/**
 * @brief glGetGraphicsResetStatusEXT() with the driver's answer sanitized.
 * @return a valid reset status (see sanitizeResetStatus()).
 */
GLenum glGetGraphicsResetStatusEXT(void) {
    return sanitizeResetStatus(__glGetGraphicsResetStatusEXT());
}

/**
 * @brief glGetGraphicsResetStatusKHR() with the driver's answer sanitized.
 * @return a valid reset status (see sanitizeResetStatus()).
 */
GLenum glGetGraphicsResetStatusKHR(void) {
    return sanitizeResetStatus(__glGetGraphicsResetStatusKHR());
}

/*
 * glShaderSource() is wrapped to work around shader compiler bugs of old drivers:
 *
 * - Drivers that support external textures in GLSL ES 3.00 shaders but only
 *   advertise GL_OES_EGL_image_external, not GL_OES_EGL_image_external_essl3
 *   (e.g. Adreno 3xx): shaders that enable the essl3 extension fail to compile,
 *   so its name is replaced with the base extension (padded with spaces).
 *
 * - Adreno 3xx: glLinkProgram() crashes (SIGSEGV in libsc-a3xx.so) on loops
 *   whose breaks sit in nested if/else branches, e.g. the
 *   `do { if (a) { if (b) { ...; break; } else { ...; break; } } ... } while(false);`
 *   blocks SPIRV-Cross emits for functions with several return statements
 *   (Flutter/Impeller shaders), and a switch often runs the wrong case if two
 *   labels share one. Both are written with ifs (see shader_rewrite.cpp).
 *
 * - Adreno 3xx: in fragment shaders, mediump uniform block members whose
 *   std140 offset is not a multiple of 16 read as 0 (e.g. a float right after
 *   a vec2; members at vec4 slot starts read fine). Flutter/Impeller declares
 *   its FragInfo members without a precision qualifier under
 *   `precision mediump float`, so e.g. the SDF circle shader sees radius 0
 *   and draws nothing. Uniform block members are promoted to highp.
 *
 * - Adreno 3xx: glLinkProgram() effectively hangs (minutes, in libsc-a3xx.so) on
 *   if/else-if chains nested one level deeper per branch. Firefox WebRender's
 *   cs_svg_filter_node shader picks one of ~47 filters through a chain 32 levels
 *   deep; linking never finished, so Firefox killed its GPU process on every
 *   page with an SVG filter. Long chains that test one input against distinct
 *   constants are flattened (see shader_rewrite.cpp): that shader then links
 *   in ~5 s, once, after which the driver finds it in the app's shader cache.
 *
 * - Adreno 3xx: vertex shaders with many different float literals get some of them
 *   mixed up. In WebRender's ps_quad_blend that gave the CSS filters grayscale(),
 *   saturate() and hue-rotate() wrong colours. The literals are moved into local
 *   tables (see shader_rewrite.cpp), which the compiler handles correctly.
 *
 * - Adreno 3xx: floatBitsToUint() always gives 0. PPSSPP rounds gl_Position.w with
 *   it, so every 3D object of a game ended up far outside the screen and only the
 *   background colour was left. The calls are replaced with functions that go
 *   through floatBitsToInt(), which works (see shader_rewrite.cpp).
 *
 * - Adreno 3xx: pow(), sin(), sqrt() and 16 similar functions can't read a member of
 *   a uniform block directly. glLinkProgram() fails with "Internal error", crashes or
 *   never returns; the text shader of Flutter/Impeller made its apps hang at the
 *   first text. Such calls go through functions that get the member as a parameter
 *   (see shader_rewrite.cpp).
 *
 * - Adreno 3xx: an entry of a constant array is wrong if its number is calculated, e.g. in
 *   dither patterns and filter kernels, and an array without `const` that only gets
 *   constants makes the compiler end the app. The accesses become functions that choose
 *   the value with ?: (see shader_rewrite.cpp).
 *
 * - Adreno 3xx: whole numbers that a float has no room for lose their last digits, e.g. in
 *   random functions, uint(-1) is 0, and 0xFFFFFFFF without a u or an unknown #pragma line
 *   makes the compiler refuse the shader (see shader_rewrite.cpp).
 *
 * Each rewrite only happens when the current driver needs it.
 */

extern "C" {
    void __glShaderSource(GLuint shader, GLsizei count, const GLchar *const *string,
                          const GLint *length);
}

static bool hasGlExtension(const char* extensions, const char* name) {
    if (!extensions) return false;
    const size_t len = strlen(name);
    for (const char* p = extensions; (p = strstr(p, name)) != nullptr; p += len) {
        if ((p == extensions || p[-1] == ' ') && (p[len] == ' ' || p[len] == '\0')) {
            return true;
        }
    }
    return false;
}

enum : int {
    kQuirkUnknown = -1,
    kQuirkExternalEssl3 = 1 << 0,
    kQuirkControlFlow = 1 << 1,
    kQuirkHighpUniformBlocks = 1 << 2,
    kQuirkFlattenIfChains = 1 << 3,
    kQuirkPoolVertexLiterals = 1 << 4,
    kQuirkFloatBitsToUint = 1 << 5,
    kQuirkCopyBlockOperands = 1 << 6,
    kQuirkBlitOrder = 1 << 7, // not about shaders, see blit_order.h
    kQuirkConstantTables = 1 << 8,
    kQuirkStrictParser = 1 << 9,
};

static int shaderSourceQuirks() {
    // One driver per process, so the result is computed once.
    static std::atomic<int> state{kQuirkUnknown};
    int q = state.load(std::memory_order_relaxed);
    if (q == kQuirkUnknown) {
        const char* ext = reinterpret_cast<const char*>(__glGetString(GL_EXTENSIONS));
        const char* renderer = reinterpret_cast<const char*>(__glGetString(GL_RENDERER));
        if (!ext || !renderer) return 0; // no current context; retry next time
        q = 0;
        if (!hasGlExtension(ext, "GL_OES_EGL_image_external_essl3") &&
            hasGlExtension(ext, "GL_OES_EGL_image_external")) {
            q |= kQuirkExternalEssl3;
            ALOGI("glShaderSource: driver lacks GL_OES_EGL_image_external_essl3, "
                  "rewriting it to GL_OES_EGL_image_external");
        }
        if (strncmp(renderer, "Adreno (TM) 3", strlen("Adreno (TM) 3")) == 0) {
            q |= kQuirkControlFlow | kQuirkHighpUniformBlocks | kQuirkFlattenIfChains |
                    kQuirkPoolVertexLiterals | kQuirkFloatBitsToUint |
                    kQuirkCopyBlockOperands | kQuirkBlitOrder | kQuirkConstantTables |
                    kQuirkStrictParser;
            ALOGI("glShaderSource: %s, simplifying loops and switches, flattening long "
                  "if/else chains, promoting uniform block members to highp and copying "
                  "them for pow() etc., pooling vertex shader literals, replacing "
                  "floatBitsToUint()", renderer);
        }
        // To find out whether one of them makes trouble: the sum of those that are not wanted.
        char off[PROP_VALUE_MAX] = "";
        if (__system_property_get("debug.gles.quirks_off", off) > 0) {
            q &= ~static_cast<int>(strtol(off, nullptr, 0));
            ALOGI("glShaderSource: debug.gles.quirks_off=%s, left: %#x", off, q);
        }
        state.store(q, std::memory_order_relaxed);
    }
    return q;
}

void glShaderSource(GLuint shader, GLsizei count, const GLchar *const *string,
                    const GLint *length) {
    static constexpr char kEssl3[] = "GL_OES_EGL_image_external_essl3";
    static constexpr size_t kEssl3Len = sizeof(kEssl3) - 1;
    static constexpr size_t kBaseLen = sizeof("GL_OES_EGL_image_external") - 1;

    if (count <= 0 || string == nullptr) {
        return __glShaderSource(shader, count, string, length);
    }

    auto piece = [&](GLsizei i) -> std::string_view {
        if (!string[i]) return {};
        return std::string_view(string[i], (length && length[i] >= 0)
                                                   ? static_cast<size_t>(length[i])
                                                   : strlen(string[i]));
    };

    bool hasEssl3 = false, hasFlow = false, hasUniform = false, hasElse = false;
    bool hasPosition = false, hasBitsToUint = false;
    bool hasTable = false, hasHex = false, hasPragma = false;
    for (GLsizei i = 0; i < count; i++) {
        const std::string_view p = piece(i);
        hasEssl3 = hasEssl3 || p.find(kEssl3) != std::string_view::npos;
        hasFlow = hasFlow || p.find("while") != std::string_view::npos ||
                p.find("switch") != std::string_view::npos ||
                p.find("break") != std::string_view::npos ||
                p.find("continue") != std::string_view::npos;
        hasUniform = hasUniform || p.find("uniform") != std::string_view::npos;
        hasElse = hasElse || p.find("else") != std::string_view::npos;
        hasPosition = hasPosition || p.find("gl_Position") != std::string_view::npos;
        hasBitsToUint = hasBitsToUint || p.find("floatBitsToUint") != std::string_view::npos;
        hasTable = hasTable || p.find("](") != std::string_view::npos ||
                p.find("] (") != std::string_view::npos;
        hasHex = hasHex || p.find("int") != std::string_view::npos ||
                p.find("0x") != std::string_view::npos;
        hasPragma = hasPragma || p.find("pragma") != std::string_view::npos;
    }
    if (!hasEssl3 && !hasFlow && !hasUniform && !hasElse && !hasPosition && !hasBitsToUint &&
        !hasTable && !hasHex && !hasPragma) {
        return __glShaderSource(shader, count, string, length);
    }
    const int quirks = shaderSourceQuirks();
    const bool essl3 = hasEssl3 && (quirks & kQuirkExternalEssl3);
    const bool flow = hasFlow && (quirks & kQuirkControlFlow);
    const bool highp = hasUniform && (quirks & kQuirkHighpUniformBlocks);
    const bool chains = hasElse && (quirks & kQuirkFlattenIfChains);
    const bool pool = hasPosition && (quirks & kQuirkPoolVertexLiterals);
    // Our own cure for whole numbers uses it, too.
    const bool bits = (hasBitsToUint || hasHex) && (quirks & kQuirkFloatBitsToUint);
    const bool copy = hasUniform && (quirks & kQuirkCopyBlockOperands);
    const bool tables = hasTable && (quirks & kQuirkConstantTables);
    const bool parser = (hasHex || hasPragma) && (quirks & kQuirkStrictParser);
    if (!essl3 && !flow && !highp && !chains && !pool && !bits && !copy && !tables && !parser) {
        return __glShaderSource(shader, count, string, length);
    }

    // The driver concatenates the pieces anyway; join them so that rewrites can
    // see whole statements.
    std::string src;
    for (GLsizei i = 0; i < count; i++) {
        src.append(piece(i));
    }
    if (essl3) {
        for (size_t pos = 0; (pos = src.find(kEssl3, pos)) != std::string::npos;
             pos += kEssl3Len) {
            src.replace(pos + kBaseLen, kEssl3Len - kBaseLen, kEssl3Len - kBaseLen, ' ');
        }
    }
    if (parser) {
        android::gles::dropUnknownPragmas(src);
    }
    if (flow) {
        android::gles::simplifyControlFlow(src);
    }
    if (tables) {
        // Inserts text, like the others from here on: after the offset-preserving rewrite above.
        if (const size_t n = android::gles::replaceConstantTables(src)) {
            ALOGI("glShaderSource: replaced %zu table(s) of constants in shader %u", n, shader);
        }
    }
    if (parser) {
        android::gles::keepIntegerLiterals(src);
    }
    if (chains) {
        if (const size_t n = android::gles::flattenIfElseChains(src)) {
            ALOGI("glShaderSource: flattened %zu long if/else chain(s) in shader %u", n, shader);
        }
        // Same Adreno 3xx linker cost: the 6-way SetSat sort in WebRender's SVG filter shader.
        if (const size_t n = android::gles::simplifySortedSaturation(src)) {
            ALOGI("glShaderSource: simplified %zu SetSat expansion(s) in shader %u", n, shader);
        }
    }
    if (pool) {
        if (const size_t n = android::gles::poolVertexLiterals(src)) {
            ALOGI("glShaderSource: moved %zu float literals into tables in shader %u", n, shader);
        }
    }
    if (highp) {
        android::gles::promoteUniformBlockPrecision(src);
    }
    if (bits) {
        android::gles::replaceFloatBitsToUint(src);
    }
    if (copy) {
        android::gles::copyUniformBlockOperands(src);
    }
    const GLchar* ptr = src.c_str();
    const GLint len = static_cast<GLint>(src.size());
    __glShaderSource(shader, 1, &ptr, &len);
}

/*
 * The functions for compressed textures are wrapped because GPUs like the Adreno 3xx can't read
 * ASTC textures, but some games have no others: these are converted to ETC2 (see astc_emulation.h).
 */

extern "C" {
void __glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                              GLsizei height, GLint border, GLsizei imageSize, const void* data);
void __glCompressedTexImage3D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                              GLsizei height, GLsizei depth, GLint border, GLsizei imageSize,
                              const void* data);
void __glCompressedTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                                 GLsizei width, GLsizei height, GLenum format, GLsizei imageSize,
                                 const void* data);
void __glCompressedTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                                 GLint zoffset, GLsizei width, GLsizei height, GLsizei depth,
                                 GLenum format, GLsizei imageSize, const void* data);
void __glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                      GLsizei height);
void __glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                      GLsizei height, GLsizei depth);
void __glTexStorage2DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                         GLsizei height);
void __glTexStorage3DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                         GLsizei height, GLsizei depth);
}

/**
 * @brief glCompressedTexImage2D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                            GLsizei height, GLint border, GLsizei imageSize, const void* data) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexImage2D(target, level, internalformat, width, height, border,
                                             imageSize, data);
    }
    __glCompressedTexImage2D(target, level, internalformat, width, height, border, imageSize, data);
}

/**
 * @brief glCompressedTexImage3D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glCompressedTexImage3D(GLenum target, GLint level, GLenum internalformat, GLsizei width,
                            GLsizei height, GLsizei depth, GLint border, GLsizei imageSize,
                            const void* data) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexImage3D(target, level, internalformat, width, height, depth,
                                             border, imageSize, data);
    }
    __glCompressedTexImage3D(target, level, internalformat, width, height, depth, border, imageSize,
                             data);
}

/**
 * @brief glCompressedTexSubImage2D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glCompressedTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                               GLsizei width, GLsizei height, GLenum format, GLsizei imageSize,
                               const void* data) {
    if (android::gles::emulatesAstc(format)) {
        return android::gles::astcTexSubImage2D(target, level, xoffset, yoffset, width, height,
                                                format, imageSize, data);
    }
    __glCompressedTexSubImage2D(target, level, xoffset, yoffset, width, height, format, imageSize,
                                data);
}

/**
 * @brief glCompressedTexSubImage3D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glCompressedTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                               GLint zoffset, GLsizei width, GLsizei height, GLsizei depth,
                               GLenum format, GLsizei imageSize, const void* data) {
    if (android::gles::emulatesAstc(format)) {
        return android::gles::astcTexSubImage3D(target, level, xoffset, yoffset, zoffset, width,
                                                height, depth, format, imageSize, data);
    }
    __glCompressedTexSubImage3D(target, level, xoffset, yoffset, zoffset, width, height, depth,
                                format, imageSize, data);
}

/**
 * @brief glTexStorage2D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                    GLsizei height) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexStorage2D(target, levels, internalformat, width, height);
    }
    __glTexStorage2D(target, levels, internalformat, width, height);
}

/**
 * @brief glTexStorage3D(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                    GLsizei height, GLsizei depth) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexStorage3D(target, levels, internalformat, width, height,
                                               depth);
    }
    __glTexStorage3D(target, levels, internalformat, width, height, depth);
}

/**
 * @brief glTexStorage2DEXT(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexStorage2DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                       GLsizei height) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexStorage2D(target, levels, internalformat, width, height);
    }
    __glTexStorage2DEXT(target, levels, internalformat, width, height);
}

/**
 * @brief glTexStorage3DEXT(), which also takes ASTC textures if the driver doesn't.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexStorage3DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width,
                       GLsizei height, GLsizei depth) {
    if (android::gles::emulatesAstc(internalformat)) {
        return android::gles::astcTexStorage3D(target, levels, internalformat, width, height,
                                               depth);
    }
    __glTexStorage3DEXT(target, levels, internalformat, width, height, depth);
}

/*
 * glBlitFramebuffer() and the uploads are wrapped because the Adreno 3xx driver doesn't keep them
 * in order (see blit_order.h).
 */

extern "C" {
void __glBlitFramebuffer(GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0,
                         GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter);
void __glTexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                    GLint border, GLenum format, GLenum type, const void* pixels);
void __glTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width,
                       GLsizei height, GLenum format, GLenum type, const void* pixels);
void __glTexImage3D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                    GLsizei depth, GLint border, GLenum format, GLenum type, const void* pixels);
void __glTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
                       GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type,
                       const void* pixels);
}

/**
 * @brief glBlitFramebuffer(), which remembers its source if the driver forgets it.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glBlitFramebuffer(GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0,
                       GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter) {
    __glBlitFramebuffer(srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask, filter);
    if ((mask & GL_COLOR_BUFFER_BIT) && (shaderSourceQuirks() & kQuirkBlitOrder)) {
        android::gles::noteBlitSource();
    }
}

/**
 * @brief glTexImage2D(), after the blits that still need the texture as it was.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexImage2D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                  GLint border, GLenum format, GLenum type, const void* pixels) {
    android::gles::awaitBlits(target);
    __glTexImage2D(target, level, internalformat, width, height, border, format, type, pixels);
}

/**
 * @brief glTexSubImage2D(), after the blits that still need the texture as it was.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width,
                     GLsizei height, GLenum format, GLenum type, const void* pixels) {
    android::gles::awaitBlits(target);
    __glTexSubImage2D(target, level, xoffset, yoffset, width, height, format, type, pixels);
}

/**
 * @brief glTexImage3D(), after the blits that still need the texture as it was.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexImage3D(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height,
                  GLsizei depth, GLint border, GLenum format, GLenum type, const void* pixels) {
    android::gles::awaitBlits(target);
    __glTexImage3D(target, level, internalformat, width, height, depth, border, format, type,
                   pixels);
}

/**
 * @brief glTexSubImage3D(), after the blits that still need the texture as it was.
 * @param see OpenGL ES.
 * @return nothing.
 */
void glTexSubImage3D(GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
                     GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type,
                     const void* pixels) {
    android::gles::awaitBlits(target);
    __glTexSubImage3D(target, level, xoffset, yoffset, zoffset, width, height, depth, format, type,
                      pixels);
}
