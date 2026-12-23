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
 * Removes `do { ... } while (false);` wrappers (as emitted by SPIRV-Cross for
 * structured selections) when every break that targets the wrapper is in tail
 * position, i.e. nothing but further such breaks can run after it. Then the
 * wrapper and those breaks are redundant and are replaced with spaces, so all
 * offsets in the source stay unchanged.
 *
 * Returns the number of wrappers removed. Sources that do not parse are left
 * untouched.
 */
size_t flattenTrivialDoWhile(std::string& src);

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

} // namespace gles
} // namespace android
