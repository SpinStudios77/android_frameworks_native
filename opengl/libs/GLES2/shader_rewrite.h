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

#include <string>

namespace android {
namespace gles {

/*
 * Writes loops and switches in a way that the Adreno 3xx driver can take. Its linker crashes on
 * many of those that SPIRV-Cross makes of functions with several return statements, e.g. on
 * Flutter's line shader, and needs seconds for others. If two labels of a switch share a case, it
 * often runs the wrong one.
 * - `do { ... } while (false);` goes, together with the breaks that target it. Behind an early
 *   exit, `if (c) { ...; break; } rest`, the rest becomes the else branch. Breaks in deeper levels
 *   set a variable, and what follows them only runs if it isn't set.
 * - The same is done with the body of a loop that has a break or continue in deeper levels: a
 *   variable then tells at its end whether to leave. Loops with nothing but early exits stay.
 * - A switch becomes a row of ifs.
 * - Statements that can't run because of a break or continue in front of them go.
 * What would get more than 12 levels deeper stays: the linker needs long for that, too.
 *
 * Returns the number of changes. Sources that do not parse are left untouched; text is inserted,
 * so run this after offset-preserving rewrites.
 */
size_t simplifyControlFlow(std::string& src);

/*
 * Makes every float/int-family member of every uniform block highp: lowp and
 * mediump qualifiers are replaced, members without a qualifier get one. bool
 * and struct-typed members are left alone. Uniform blocks only exist in GLSL
 * ES 3.00+, where highp is always available in all stages.
 *
 * Returns the number of members changed. Sources that do not parse are left
 * untouched.
 */
size_t promoteUniformBlockPrecision(std::string& src);

/*
 * Flattens long if/else-if chains (8+ branches, in either `else if` or the
 * `else { if ... }` spelling glsl-optimizer emits) whose leading conditions all
 * compare one input or uniform against distinct integer literals, e.g.
 * `if (kind == 0 || kind == 1) A else if (kind == 2) B else C`, into
 * `if (kind == 0 || kind == 1) A  if (kind == 2) B  if (!(kind == 0 || kind == 1 || kind == 2)) C`.
 * Those conditions are mutually exclusive and no branch can change the value
 * they read, so the result is the same; the nesting depth drops from one level
 * per branch to two. The part of a chain after its last such branch is kept,
 * guarded by the negated conditions, and is itself flattened on the next pass.
 *
 * Returns the number of chains rewritten. Sources that do not parse are left
 * untouched; text is inserted, so run this after offset-preserving rewrites.
 */
size_t flattenIfElseChains(std::string& src);

/*
 * Replaces the 6-way branch expansion of the W3C compositing SetSat(C, s)
 * function that glsl-optimizer emits for Firefox WebRender's SVG filter shader
 * (sort the channels into min/mid/max, then max -> s, mid -> (mid - min) * s /
 * (max - min), min -> 0, all -> 0 when max == min) with its branch-free form
 * (C - min) * s / (max - min). The statement is only replaced when its tokens,
 * with every variable renamed in order of first appearance, match the known
 * expansion exactly, so any other code is left alone. Each expansion costs the
 * Adreno 3xx linker about 2 s.
 *
 * Returns the number of statements replaced. Text is inserted, so run this
 * after offset-preserving rewrites.
 */
size_t simplifySortedSaturation(std::string& src);

/*
 * Moves the float literals of a GLSL ES 3.00+ vertex shader's main() into local
 * vec4 tables at its start (`highp vec4 litpool_0 = vec4(0.2126, 0.7874, ...);`,
 * used as `litpool_0.x`) when it has 20 or more different ones besides 0.0 and
 * 1.0. The values stay the same. The Adreno 3xx compiler mixes up literals in
 * such shaders: Firefox WebRender's ps_quad_blend builds a colour matrix per CSS
 * filter in the branches of an if/else chain, and single elements of the
 * grayscale, saturate and hue-rotate matrices came out wrong (e.g. 0.289 instead
 * of 0.0722). The tables must not be const, or the literals are folded back.
 *
 * Returns the number of literals moved. Other shaders, and sources that do not
 * parse, are left untouched; text is inserted, so run this after
 * offset-preserving rewrites.
 */
size_t poolVertexLiterals(std::string& src);

/*
 * Replaces the calls of floatBitsToUint() in a GLSL ES 3.00+ shader with calls of
 * lineage_floatBitsToUint(), overloaded functions that are added in front of the
 * shader's first statement and go through floatBitsToInt(): converting an int to a
 * uint keeps its bits, so the result is the same. The Adreno 3xx compiler accepts
 * floatBitsToUint(), but its result is 0; PPSSPP rounds gl_Position.w with it, so no
 * 3D object of a game was visible.
 *
 * Returns the number of calls replaced. Shaders without a safe place for the
 * functions are left untouched; text is inserted, so run this after
 * offset-preserving rewrites.
 */
size_t replaceFloatBitsToUint(std::string& src);

/*
 * In a GLSL ES 3.00+ shader, sends the calls of pow(), sin(), sqrt() and similar functions that
 * have a member of a uniform block among their arguments through functions of the same meaning,
 * e.g. lineage_pow(), that are added in front of the shader's first statement. The Adreno 3xx
 * compiler can't take such a member as the direct operand of these instructions: it leaves a
 * stray word in its intermediate code, and glLinkProgram() fails with "Internal error", crashes
 * or never returns. A parameter of a function is copied first. Flutter draws text with
 * pow(alpha, frag_info.text_contrast), so its apps never got past their first screen.
 *
 * Returns the number of calls replaced. Shaders without a safe place for the functions, and
 * sources that do not parse, are left untouched; text is inserted, so run this after
 * offset-preserving rewrites.
 */
size_t copyUniformBlockOperands(std::string& src);

/**
 * @brief  Replaces accesses to tables of constants (`const float a[4] = float[](...); ... a[i]`)
 *         with calls of functions that choose the value with nested ?:.
 *
 * The compiler for Adreno 3xx gives wrong values for entries of constant arrays whose number is
 * calculated: always for float, int and uint, for the others in vertex shaders and functions. An
 * array without `const` that only gets constants even makes it end the whole app ("ENCODE FATAL
 * ERROR"). Accesses with a fixed number are right and stay.
 *
 * @param  src shader source, modified in place (GLSL ES 3.00 and later).
 * @return number of tables replaced.
 */
size_t replaceConstantTables(std::string& src);

/**
 * @brief  Makes whole numbers keep all their digits.
 *
 * The compiler for Adreno 3xx rounds them like floats: 1013904223u becomes 1013904192, which ruins
 * the usual random functions. It makes uint(-1) and uint(~0) 0, and refuses 0xFFFFFFFF without a u
 * ("Integer overflow"). floatBitsToUint(uintBitsToFloat(n)) is right everywhere except in constant
 * expressions; uses of constants with such a number are replaced, too.
 *
 * @param  src shader source, modified in place (GLSL ES 3.00 and later).
 * @return number of places changed.
 */
size_t keepIntegerLiterals(std::string& src);

/**
 * @brief  Blanks #pragma lines, except those for STDGL.
 *
 * Unknown ones have to be ignored; the compiler for Adreno 3xx refuses the shader instead.
 *
 * @param  src shader source, modified in place.
 * @return number of lines removed.
 */
size_t dropUnknownPragmas(std::string& src);

} // namespace gles
} // namespace android
