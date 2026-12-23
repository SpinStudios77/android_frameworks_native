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

#include "shader_rewrite.h"

#include <ctype.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace android {
namespace gles {

namespace {

// flattenIfElseChains(): chains shorter than this are left alone (they compile fine), and the
// rewrite is repeated at most this many times for chains nested inside rewritten ones.
constexpr size_t kMinChainLength = 8;
constexpr int kMaxChainPasses = 8;

// poolVertexLiterals(): vertex shaders with fewer different float literals are left alone.
constexpr size_t kMinPooledLiterals = 20;

struct Token {
    std::string_view text;
    size_t begin;
    size_t end;
};

std::vector<Token> tokenize(const std::string& src) {
    std::vector<Token> out;
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const char c = src[i];
        if (isspace(static_cast<unsigned char>(c))) {
            i++;
        } else if (c == '/' && i + 1 < n && src[i + 1] == '/') {
            while (i < n && src[i] != '\n') i++;
        } else if (c == '/' && i + 1 < n && src[i + 1] == '*') {
            size_t e = src.find("*/", i + 2);
            i = (e == std::string::npos) ? n : e + 2;
        } else if (c == '#') {
            // Preprocessor directive, up to the end of the (possibly continued) line.
            while (i < n && src[i] != '\n') {
                if (src[i] == '\\' && i + 1 < n && src[i + 1] == '\n') i++;
                i++;
            }
        } else if (isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.') {
            size_t s = i;
            while (i < n &&
                   (isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_' || src[i] == '.')) {
                i++;
            }
            out.push_back({std::string_view(src).substr(s, i - s), s, i});
        } else {
            out.push_back({std::string_view(src).substr(i, 1), i, i + 1});
            i++;
        }
    }
    return out;
}

enum class Kind { Simple, Block, If, Loop, Do, Break, Continue };

struct Node {
    Kind kind;
    size_t first; // first token
    size_t last;  // one past the last token
    int a = -1;   // If: then-branch; Loop/Do: body
    int b = -1;   // If: else-branch
    std::vector<int> kids; // Block
    size_t whileTok = 0;   // Do: index of the `while` token
    bool falseCond = false; // Do: condition is literally `false`
};

class Parser {
public:
    Parser(const std::vector<Token>& toks, std::vector<Node>& nodes) : t(toks), nodes(nodes) {}

    // Parses one statement at token i; returns the node index or -1 on error.
    int statement(int depth) {
        if (depth > kMaxDepth || i >= t.size()) return -1;
        const size_t start = i;
        const std::string_view v = t[i].text;
        if (v == "{") {
            i++;
            std::vector<int> kids;
            while (i < t.size() && t[i].text != "}") {
                int k = statement(depth + 1);
                if (k < 0) return -1;
                kids.push_back(k);
            }
            if (!eat("}")) return -1;
            int n = add(Kind::Block, start);
            nodes[n].kids = std::move(kids);
            return n;
        }
        if (v == "if") {
            i++;
            if (!parens()) return -1;
            int a = statement(depth + 1);
            if (a < 0) return -1;
            int b = -1;
            if (i < t.size() && t[i].text == "else") {
                i++;
                b = statement(depth + 1);
                if (b < 0) return -1;
            }
            int n = add(Kind::If, start);
            nodes[n].a = a;
            nodes[n].b = b;
            return n;
        }
        if (v == "for" || v == "while" || v == "switch") {
            i++;
            if (!parens()) return -1;
            int body = statement(depth + 1);
            if (body < 0) return -1;
            int n = add(Kind::Loop, start);
            nodes[n].a = body;
            return n;
        }
        if (v == "do") {
            i++;
            int body = statement(depth + 1);
            if (body < 0) return -1;
            const size_t w = i;
            if (!eat("while")) return -1;
            const size_t c0 = i;
            if (!parens()) return -1;
            const bool isFalse = (i - c0 == 3) && t[c0 + 1].text == "false";
            if (!eat(";")) return -1;
            int n = add(Kind::Do, start);
            nodes[n].a = body;
            nodes[n].whileTok = w;
            nodes[n].falseCond = isFalse;
            return n;
        }
        if (v == "break" || v == "continue") {
            i++;
            if (!eat(";")) return -1;
            return add(v == "break" ? Kind::Break : Kind::Continue, start);
        }
        // Anything else (declarations, expressions, return, continue, discard,
        // case labels) runs to the next ';' outside parentheses/brackets.
        int d = 0;
        while (i < t.size()) {
            const std::string_view x = t[i++].text;
            if (x == "(" || x == "[") {
                d++;
            } else if (x == ")" || x == "]") {
                d--;
            } else if (x == ";" && d == 0) {
                return add(Kind::Simple, start);
            } else if ((x == "{" || x == "}") && d == 0) {
                return -1;
            }
        }
        return -1;
    }

    size_t i = 0;

private:
    static constexpr int kMaxDepth = 128;

    int add(Kind k, size_t start) {
        Node n;
        n.kind = k;
        n.first = start;
        n.last = i;
        nodes.push_back(std::move(n));
        return static_cast<int>(nodes.size() - 1);
    }
    bool eat(std::string_view v) {
        if (i >= t.size() || t[i].text != v) return false;
        i++;
        return true;
    }
    bool parens() {
        if (!eat("(")) return false;
        int d = 1;
        while (d > 0 && i < t.size()) {
            const std::string_view x = t[i++].text;
            if (x == "(") d++;
            if (x == ")") d--;
        }
        return d == 0;
    }

    const std::vector<Token>& t;
    std::vector<Node>& nodes;
};

// Does node contain a break or continue that targets the innermost enclosing do?
bool hasBreak(const std::vector<Node>& nodes, int idx) {
    const Node& n = nodes[idx];
    switch (n.kind) {
        case Kind::Break:
        case Kind::Continue:
            return true;
        case Kind::If:
            return hasBreak(nodes, n.a) || (n.b >= 0 && hasBreak(nodes, n.b));
        case Kind::Block:
            for (int k : n.kids) {
                if (hasBreak(nodes, k)) return true;
            }
            return false;
        default: // breaks inside nested loops/switches target those
            return false;
    }
}

// True if every break inside node that targets the enclosing do is in tail
// position and there is no continue targeting it; those breaks are appended to
// `breaks`.
bool tailBreaks(const std::vector<Node>& nodes, int idx, std::vector<int>& breaks) {
    const Node& n = nodes[idx];
    switch (n.kind) {
        case Kind::Break:
            breaks.push_back(idx);
            return true;
        case Kind::If:
            return tailBreaks(nodes, n.a, breaks) && (n.b < 0 || tailBreaks(nodes, n.b, breaks));
        case Kind::Block: {
            // Trailing breaks are all dead or tail; the statement before them is
            // the tail statement; everything earlier must not break.
            int last = static_cast<int>(n.kids.size()) - 1;
            while (last >= 0 && nodes[n.kids[last]].kind == Kind::Break) last--;
            for (int j = 0; j < static_cast<int>(n.kids.size()); j++) {
                const int k = n.kids[j];
                if (j < last) {
                    if (hasBreak(nodes, k)) return false;
                } else if (j == last) {
                    if (!tailBreaks(nodes, k, breaks)) return false;
                } else {
                    breaks.push_back(k);
                }
            }
            return true;
        }
        default:
            return !hasBreak(nodes, idx);
    }
}

struct Hit {
    int doNode;
    std::vector<int> breaks;
};

void collect(const std::vector<Node>& nodes, int idx, std::vector<Hit>& hits) {
    const Node& n = nodes[idx];
    switch (n.kind) {
        case Kind::Do:
            if (n.falseCond && nodes[n.a].kind == Kind::Block) {
                Hit h{idx, {}};
                if (tailBreaks(nodes, n.a, h.breaks)) hits.push_back(std::move(h));
            }
            collect(nodes, n.a, hits);
            break;
        case Kind::Loop:
            collect(nodes, n.a, hits);
            break;
        case Kind::If:
            collect(nodes, n.a, hits);
            if (n.b >= 0) collect(nodes, n.b, hits);
            break;
        case Kind::Block:
            for (int k : n.kids) collect(nodes, k, hits);
            break;
        default:
            break;
    }
}

} // namespace

size_t flattenTrivialDoWhile(std::string& src) {
    const std::vector<Token> t = tokenize(src);
    std::vector<Node> nodes;
    std::vector<Hit> hits;

    // Parse every function body: a top-level '{' that follows ')'.
    int depth = 0;
    for (size_t i = 0; i < t.size();) {
        const std::string_view v = t[i].text;
        if (v == "{" && depth == 0 && i > 0 && t[i - 1].text == ")") {
            Parser p(t, nodes);
            p.i = i;
            int body = p.statement(0);
            if (body < 0) return 0; // unexpected syntax: leave the source alone
            collect(nodes, body, hits);
            i = p.i;
            continue;
        }
        if (v == "{") depth++;
        if (v == "}") depth--;
        i++;
    }

    auto blank = [&](size_t firstTok, size_t lastTok) {
        for (size_t j = t[firstTok].begin; j < t[lastTok - 1].end; j++) {
            if (src[j] != '\n') src[j] = ' ';
        }
    };
    for (const Hit& h : hits) {
        const Node& d = nodes[h.doNode];
        blank(d.first, d.first + 1);  // do
        blank(d.whileTok, d.last);    // while (false);
        for (int b : h.breaks) blank(nodes[b].first, nodes[b].last);
    }
    return hits.size();
}

namespace {

bool isPrecisionType(std::string_view v) {
    static constexpr std::string_view kTypes[] = {
            "float", "vec2",   "vec3",   "vec4",   "mat2",   "mat3",   "mat4",
            "mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4", "mat4x2",
            "mat4x3", "mat4x4", "int",    "ivec2",  "ivec3",  "ivec4",  "uint",
            "uvec2",  "uvec3",  "uvec4",
    };
    for (std::string_view t : kTypes) {
        if (v == t) return true;
    }
    return false;
}

} // namespace

size_t promoteUniformBlockPrecision(std::string& src) {
    const std::vector<Token> t = tokenize(src);
    struct Edit {
        size_t begin;
        size_t end; // == begin: insertion
        std::string_view text;
    };
    std::vector<Edit> edits;

    // Uniform block: `uniform <name> {` at global scope (optionally preceded by
    // a layout qualifier, which does not matter here).
    int depth = 0;
    for (size_t i = 0; i < t.size(); i++) {
        const std::string_view v = t[i].text;
        if (v == "{") depth++;
        if (v == "}") depth--;
        if (depth != 0 || v != "uniform" || i + 2 >= t.size() || t[i + 2].text != "{") continue;

        size_t j = i + 3;
        while (j < t.size() && t[j].text != "}") {
            // Member declaration: [layout(...)] [precision] type name[...];
            if (t[j].text == "layout") {
                j++;
                if (j >= t.size() || t[j].text != "(") return 0;
                while (j < t.size() && t[j].text != ")") j++;
                if (j >= t.size()) return 0;
                j++;
            }
            if (j >= t.size()) return 0;
            const std::string_view m = t[j].text;
            if (m == "lowp" || m == "mediump") {
                edits.push_back({t[j].begin, t[j].end, "highp"});
            } else if (isPrecisionType(m)) {
                edits.push_back({t[j].begin, t[j].begin, "highp "});
            } // highp, bool and struct types: leave alone
            while (j < t.size() && t[j].text != ";") {
                if (t[j].text == "{" || t[j].text == "}") return 0; // unexpected syntax
                j++;
            }
            if (j >= t.size()) return 0;
            j++;
        }
        if (j >= t.size()) return 0;
        i = j; // the block's closing '}'; depth is unchanged (we never counted its '{')
    }

    for (auto e = edits.rbegin(); e != edits.rend(); ++e) {
        src.replace(e->begin, e->end - e->begin, e->text);
    }
    return edits.size();
}

namespace {

// A chain of `if (c0) s0 else if (c1) s1 ... [else d]`, in either spelling: `else if` or
// `else { if ... }` (glsl-optimizer writes the latter, nesting one level deeper per branch).
struct ChainBranch {
    size_t condFirst; // first token inside the condition's parentheses
    size_t condLast;  // the closing ')' of the condition
    int then;         // statement node run when the condition holds
    int ifNode;       // the If node that tests this condition
};

// Is node an empty statement (a lone ';', which glsl-optimizer leaves after blocks)?
bool isEmptyStatement(const std::vector<Token>& t, const std::vector<Node>& nodes, int idx) {
    const Node& n = nodes[idx];
    return n.kind == Kind::Simple && n.last - n.first == 1 && t[n.first].text == ";";
}

// If the else-branch `idx` is just another if statement, returns that If node, else -1.
int elseIf(const std::vector<Token>& t, const std::vector<Node>& nodes, int idx) {
    if (nodes[idx].kind == Kind::If) return idx;
    if (nodes[idx].kind != Kind::Block) return -1;
    int found = -1;
    for (int k : nodes[idx].kids) {
        if (isEmptyStatement(t, nodes, k)) continue;
        if (found >= 0 || nodes[k].kind != Kind::If) return -1;
        found = k;
    }
    return found;
}

// Collects the chain that starts at If node `idx`; `def` receives the final else statement or -1.
void chainOf(const std::vector<Token>& t, const std::vector<Node>& nodes, int idx,
             std::vector<ChainBranch>& out, int& def) {
    def = -1;
    for (int cur = idx;;) {
        const Node& n = nodes[cur];
        out.push_back({n.first + 2, nodes[n.a].first - 1, n.a, cur});
        if (n.b < 0) return;
        const int next = elseIf(t, nodes, n.b);
        if (next < 0) {
            def = n.b;
            return;
        }
        cur = next;
    }
}

bool isIntLiteral(std::string_view v) {
    size_t n = v.size();
    if (n > 1 && (v[n - 1] == 'u' || v[n - 1] == 'U')) n--;
    if (n == 0) return false;
    for (size_t i = 0; i < n; i++) {
        if (!isdigit(static_cast<unsigned char>(v[i]))) return false;
    }
    return true;
}

std::string_view intValue(std::string_view v) {
    if (!v.empty() && (v.back() == 'u' || v.back() == 'U')) v.remove_suffix(1);
    while (v.size() > 1 && v.front() == '0') v.remove_prefix(1);
    return v;
}

// Index of the ')' matching the '(' at token i, or `last` if there is none before it.
size_t matchingParen(const std::vector<Token>& t, size_t i, size_t last) {
    int d = 0;
    for (size_t j = i; j < last; j++) {
        if (t[j].text == "(") d++;
        if (t[j].text == ")" && --d == 0) return j;
    }
    return last;
}

// Matches a condition of the form `X == 1 || X == 2 || ...` (any parenthesization) where X is
// one read-only variable (an input or uniform, optionally swizzled, e.g. `vKind.y`) and every
// right-hand side is an integer literal. Appends the literals' values to `values` and sets
// `expr` (which must stay the same across calls for one chain). Returns false on any other form.
bool equalityDisjunction(const std::vector<Token>& t, size_t first, size_t last,
                         const std::set<std::string_view>& readOnly, std::string_view& expr,
                         std::vector<std::string_view>& values) {
    while (last - first >= 2 && t[first].text == "(" && matchingParen(t, first, last) == last - 1) {
        first++;
        last--;
    }
    // Split at top-level `||` (the tokenizer emits it as two '|' tokens).
    int d = 0;
    for (size_t j = first; j + 1 < last; j++) {
        const std::string_view v = t[j].text;
        if (v == "(") d++;
        if (v == ")") d--;
        if (d == 0 && v == "|" && t[j + 1].text == "|" && t[j + 1].begin == t[j].end) {
            return equalityDisjunction(t, first, j, readOnly, expr, values) &&
                   equalityDisjunction(t, j + 2, last, readOnly, expr, values);
        }
    }
    // A single comparison: X == L or L == X (the tokenizer emits `==` as two '=' tokens).
    if (last - first != 4 || t[first + 1].text != "=" || t[first + 2].text != "=" ||
        t[first + 2].begin != t[first + 1].end) {
        return false;
    }
    std::string_view x = t[first].text, lit = t[first + 3].text;
    if (isIntLiteral(x)) std::swap(x, lit);
    if (!isIntLiteral(lit) || x.empty() || isdigit(static_cast<unsigned char>(x[0]))) return false;
    const std::string_view base = x.substr(0, x.find('.'));
    if (readOnly.count(base) == 0) return false;
    if (expr.empty()) expr = x;
    if (x != expr) return false;
    values.push_back(lit);
    return true;
}

// Builds `X == v` / `X >= lo && X <= hi` terms covering exactly the given integer literals
// (all of one type: the suffix of the first, if any, is kept), joined with `||`.
std::string rangeCondition(std::string_view expr, const std::vector<std::string_view>& literals) {
    std::vector<unsigned long long> v;
    for (std::string_view l : literals) v.push_back(std::stoull(std::string(intValue(l))));
    std::sort(v.begin(), v.end());
    const std::string_view first = literals.front();
    const std::string suffix =
            (first.back() == 'u' || first.back() == 'U') ? std::string(1, first.back()) : "";
    std::string out;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j + 1 < v.size() && v[j + 1] == v[j] + 1) j++;
        if (!out.empty()) out += " || ";
        if (i == j) {
            out += "(" + std::string(expr) + " == " + std::to_string(v[i]) + suffix + ")";
        } else {
            out += "(" + std::string(expr) + " >= " + std::to_string(v[i]) + suffix + " && " +
                    std::string(expr) + " <= " + std::to_string(v[j]) + suffix + ")";
        }
        i = j + 1;
    }
    return out;
}

// Names declared at global scope as inputs or uniforms: shaders cannot write them, so a branch
// body can never change the value a later condition reads.
std::set<std::string_view> readOnlyGlobals(const std::vector<Token>& t) {
    std::set<std::string_view> names;
    int braces = 0, parens = 0;
    for (size_t i = 0; i < t.size(); i++) {
        const std::string_view v = t[i].text;
        if (v == "{") braces++;
        if (v == "}") braces--;
        if (v == "(") parens++;
        if (v == ")") parens--;
        if (braces != 0 || parens != 0) continue;
        if (v != "in" && v != "uniform" && v != "varying" && v != "attribute") continue;
        // Declarators up to ';': the identifier before each ',', ';', '[' or '='.
        int depth = 0;
        size_t j = i + 1;
        for (; j < t.size() && t[j].text != ";"; j++) {
            const std::string_view x = t[j].text;
            if (x == "{") break; // interface block: members are not handled
            if (x == "(" || x == "[") depth++;
            if (x == ")" || x == "]") depth--;
            if (depth == 0 && j + 1 < t.size()) {
                const std::string_view nx = t[j + 1].text;
                if ((nx == "," || nx == ";" || nx == "[" || nx == "=") &&
                    (isalpha(static_cast<unsigned char>(x[0])) || x[0] == '_')) {
                    names.insert(x);
                }
            }
        }
        i = j;
    }
    return names;
}

struct ChainEdit {
    size_t begin;
    size_t end;
    std::string text;
};

// Plans the rewrite of every outermost eligible chain under node `idx` (not descending into a
// chain that gets rewritten; its inner chains are handled by the next pass).
void planChains(const std::string& src, const std::vector<Token>& t,
                const std::vector<Node>& nodes, const std::set<std::string_view>& readOnly,
                int idx, std::vector<ChainEdit>& edits) {
    const Node& n = nodes[idx];
    auto text = [&](int node) {
        const Node& m = nodes[node];
        return src.substr(t[m.first].begin, t[m.last - 1].end - t[m.first].begin);
    };
    switch (n.kind) {
        case Kind::If: {
            std::vector<ChainBranch> br;
            int def = -1;
            chainOf(t, nodes, idx, br, def);
            const size_t total = br.size() + (def >= 0 ? 1 : 0);
            // Longest prefix of `X == literal` branches with pairwise distinct literals.
            std::string_view expr;
            std::vector<std::string_view> values;
            size_t prefix = 0;
            for (; prefix < br.size(); prefix++) {
                const size_t before = values.size();
                std::string_view e = expr;
                if (!equalityDisjunction(t, br[prefix].condFirst, br[prefix].condLast, readOnly, e,
                                         values)) {
                    values.resize(before);
                    break;
                }
                bool distinct = true;
                for (size_t a = before; a < values.size() && distinct; a++) {
                    for (size_t b = 0; b < a; b++) {
                        if (intValue(values[a]) == intValue(values[b])) distinct = false;
                    }
                }
                if (!distinct) {
                    values.resize(before);
                    break;
                }
                expr = e;
            }
            // The outer If spans the whole chain: every later branch is nested in its else.
            const size_t lastTok = n.last;
            const std::string_view whole = std::string_view(src).substr(
                    t[n.first].begin, t[lastTok - 1].end - t[n.first].begin);
            if (total >= kMinChainLength && prefix >= 2 &&
                whole.find('#') == std::string_view::npos) {
                // Prefix branches are mutually exclusive and read only a value no body can
                // change, so they can run as independent ifs; the rest of the chain runs only
                // when none of them matched, exactly as before.
                std::string out;
                for (size_t k = 0; k < prefix; k++) {
                    out += "if (";
                    out += src.substr(t[br[k].condFirst].begin,
                                      t[br[k].condLast - 1].end - t[br[k].condFirst].begin);
                    out += ") ";
                    out += text(br[k].then);
                    out += "\n";
                }
                int rest = -1;
                if (prefix < br.size()) rest = br[prefix].ifNode;
                else if (def >= 0) rest = def;
                if (rest >= 0) {
                    // Range checks: a long list of comparisons here costs the linker seconds.
                    out += "if (!(";
                    out += rangeCondition(expr, values);
                    out += ")) {\n";
                    out += text(rest);
                    out += "\n}\n";
                }
                edits.push_back({t[n.first].begin, t[lastTok - 1].end, std::move(out)});
                return;
            }
            planChains(src, t, nodes, readOnly, n.a, edits);
            if (n.b >= 0) planChains(src, t, nodes, readOnly, n.b, edits);
            break;
        }
        case Kind::Loop:
        case Kind::Do:
            planChains(src, t, nodes, readOnly, n.a, edits);
            break;
        case Kind::Block:
            for (int k : n.kids) planChains(src, t, nodes, readOnly, k, edits);
            break;
        default:
            break;
    }
}

} // namespace

size_t flattenIfElseChains(std::string& src) {
    size_t total = 0;
    for (int pass = 0; pass < kMaxChainPasses; pass++) {
        const std::vector<Token> t = tokenize(src);
        const std::set<std::string_view> readOnly = readOnlyGlobals(t);
        if (readOnly.empty()) return total;
        std::vector<Node> nodes;
        std::vector<ChainEdit> edits;
        int depth = 0;
        for (size_t i = 0; i < t.size();) {
            const std::string_view v = t[i].text;
            if (v == "{" && depth == 0 && i > 0 && t[i - 1].text == ")") {
                Parser p(t, nodes);
                p.i = i;
                int body = p.statement(0);
                if (body < 0) return total; // unexpected syntax: stop rewriting
                planChains(src, t, nodes, readOnly, body, edits);
                i = p.i;
                continue;
            }
            if (v == "{") depth++;
            if (v == "}") depth--;
            i++;
        }
        if (edits.empty()) break;
        // Edits never overlap (outermost chains only) and are in source order.
        for (auto e = edits.rbegin(); e != edits.rend(); ++e) {
            src.replace(e->begin, e->end - e->begin, e->text);
        }
        total += edits.size();
    }
    return total;
}

namespace {

// Signature of the SetSat expansion in WebRender's cs_svg_filter_node (Firefox 13x-16x):
// FNV-1a 64 of its normalized tokens (see normalizedHash()) and its token count.
constexpr uint64_t kSetSatHash = 0xc522b3a82b3a3c15ull;
constexpr size_t kSetSatTokens = 788;

/**
 * @brief  Is this token kept as-is by normalizedHash() (keyword, type, builtin or literal)?
 * @param  v token text.
 * @return true if the token is not a renamable identifier.
 */
bool isFixedToken(std::string_view v) {
    static const std::set<std::string_view> kKeep = {
            "if",   "else", "float", "int",  "bool", "highp", "mediump", "lowp",
            "vec2", "vec3", "vec4",  "true", "false", "min",  "max",     "return"};
    if (v.empty()) return true;
    const unsigned char c = static_cast<unsigned char>(v[0]);
    if (isdigit(c) || c == '.') return true;          // numeric literal
    if (!isalpha(c) && c != '_') return true;         // punctuation / operator
    return kKeep.count(v) != 0;
}

/**
 * @brief  Hash a token range with identifiers renamed $0, $1, ... in order of first appearance
 *         (swizzles after the first '.' kept) and tokens joined by single spaces.
 * @param  t tokens.
 * @param  first first token of the range.
 * @param  last one past the last token.
 * @return FNV-1a 64-bit hash of the normalized text.
 */
uint64_t normalizedHash(const std::vector<Token>& t, size_t first, size_t last) {
    std::vector<std::string_view> names;
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](std::string_view s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 0x100000001b3ull;
        }
    };
    for (size_t k = first; k < last; k++) {
        if (k > first) mix(" ");
        const std::string_view v = t[k].text;
        if (isFixedToken(v)) {
            mix(v);
            continue;
        }
        const size_t dot = v.find('.');
        const std::string_view base = v.substr(0, dot);
        size_t id = std::find(names.begin(), names.end(), base) - names.begin();
        if (id == names.size()) names.push_back(base);
        mix("$");
        mix(std::to_string(id));
        if (dot != std::string_view::npos) mix(v.substr(dot));
    }
    return h;
}

struct SatEdit {
    size_t begin;
    size_t end;
    std::string text;
};

/**
 * @brief  Collect SetSat expansions under a node and plan their replacement.
 * @param  src shader source.
 * @param  t tokens.
 * @param  nodes parsed statements.
 * @param  idx node to inspect.
 * @param  edits receives the planned replacements (outermost matches only).
 * @return nothing.
 */
void planSetSat(const std::string& src, const std::vector<Token>& t,
                const std::vector<Node>& nodes, int idx, std::vector<SatEdit>& edits) {
    const Node& n = nodes[idx];
    switch (n.kind) {
        case Kind::If: {
            // `if ( ( V.y > = V.x ) )`: the tokenizer splits `>=`.
            const size_t f = n.first;
            if (n.last - f == kSetSatTokens && t[f + 1].text == "(" && t[f + 2].text == "(" &&
                t[f + 4].text == ">" && t[f + 5].text == "=") {
                const std::string_view a = t[f + 3].text, b = t[f + 6].text;
                const size_t dot = a.size() >= 2 ? a.size() - 2 : 0;
                if (a.size() > 2 && a.substr(dot) == ".y" && b.size() == a.size() &&
                    b.substr(0, dot) == a.substr(0, dot) && b.substr(dot) == ".x" &&
                    normalizedHash(t, n.first, n.last) == kSetSatHash) {
                    const std::string v(a.substr(0, dot));
                    // Target: first `T.x = 0.0 ;`. Saturation: `* S ) /` in a mid formula.
                    std::string target, sat;
                    for (size_t k = n.first; k + 3 < n.last && target.empty(); k++) {
                        const std::string_view x = t[k].text;
                        if (x.size() > 2 && x.substr(x.size() - 2) == ".x" && t[k + 1].text == "=" &&
                            t[k + 2].text == "0.0" && t[k + 3].text == ";") {
                            target = std::string(x.substr(0, x.size() - 2));
                        }
                    }
                    for (size_t k = n.first; k + 3 < n.last && sat.empty(); k++) {
                        if (t[k].text == "*" && t[k + 2].text == ")" && t[k + 3].text == "/") {
                            sat = std::string(t[k + 1].text);
                        }
                    }
                    if (!target.empty() && !sat.empty()) {
                        std::string out = "{\n";
                        out += "  highp float ss_mn = min(" + v + ".x, min(" + v + ".y, " + v + ".z));\n";
                        out += "  highp float ss_mx = max(" + v + ".x, max(" + v + ".y, " + v + ".z));\n";
                        out += "  if ((ss_mn < ss_mx)) {\n";
                        out += "    " + target + " = (((" + v + ".xyz - ss_mn) * " + sat +
                               ") / (ss_mx - ss_mn));\n";
                        out += "  } else {\n";
                        out += "    " + target + " = vec3(0.0, 0.0, 0.0);\n";
                        out += "  }\n}";
                        edits.push_back({t[n.first].begin, t[n.last - 1].end, std::move(out)});
                        return;
                    }
                }
            }
            planSetSat(src, t, nodes, n.a, edits);
            if (n.b >= 0) planSetSat(src, t, nodes, n.b, edits);
            break;
        }
        case Kind::Loop:
        case Kind::Do:
            planSetSat(src, t, nodes, n.a, edits);
            break;
        case Kind::Block:
            for (int k : n.kids) planSetSat(src, t, nodes, k, edits);
            break;
        default:
            break;
    }
}

} // namespace

size_t simplifySortedSaturation(std::string& src) {
    if (src.find(">=") == std::string::npos) return 0;
    const std::vector<Token> t = tokenize(src);
    std::vector<Node> nodes;
    std::vector<SatEdit> edits;
    int depth = 0;
    for (size_t i = 0; i < t.size();) {
        const std::string_view v = t[i].text;
        if (v == "{" && depth == 0 && i > 0 && t[i - 1].text == ")") {
            Parser p(t, nodes);
            p.i = i;
            int body = p.statement(0);
            if (body < 0) return 0; // unexpected syntax: leave the source alone
            planSetSat(src, t, nodes, body, edits);
            i = p.i;
            continue;
        }
        if (v == "{") depth++;
        if (v == "}") depth--;
        i++;
    }
    // Matches never overlap and are in source order.
    for (auto e = edits.rbegin(); e != edits.rend(); ++e) {
        src.replace(e->begin, e->end - e->begin, e->text);
    }
    return edits.size();
}

namespace {

/**
 * @brief  Is this token a plain decimal float literal (digits, a point, digits)?
 * @param  v token text.
 * @return true for e.g. "0.2126"; false for integers, exponents, suffixes and identifiers.
 */
bool isPlainFloatLiteral(std::string_view v) {
    size_t points = 0;
    for (char c : v) {
        if (c == '.') {
            points++;
        } else if (!isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return points == 1 && v.size() >= 3 && v.front() != '.' && v.back() != '.';
}

} // namespace

size_t poolVertexLiterals(std::string& src) {
    if (src.find("gl_Position") == std::string::npos || src.find("#version 3") == std::string::npos ||
        src.find("litpool_") != std::string::npos) {
        return 0;
    }
    const std::vector<Token> t = tokenize(src);
    size_t body = 0; // main()'s opening brace
    for (size_t i = 0; i + 4 < t.size() && body == 0; i++) {
        if (t[i].text != "void" || t[i + 1].text != "main" || t[i + 2].text != "(") continue;
        const size_t close = t[i + 3].text == "void" ? i + 4 : i + 3; // main() or main(void)
        if (close + 1 < t.size() && t[close].text == ")" && t[close + 1].text == "{") body = close + 1;
    }
    if (body == 0) return 0;

    // Literals of main(), in order of appearance; each value gets one table element.
    std::vector<std::string_view> values;
    std::vector<std::pair<size_t, size_t>> uses; // token, element
    int depth = 0;
    for (size_t i = body; i < t.size(); i++) {
        const std::string_view v = t[i].text;
        if (v == "{") depth++;
        if (v == "}" && --depth == 0) break;
        if (v == "const") return 0; // its initializer has to stay a constant expression
        if (!isPlainFloatLiteral(v) || v == "0.0" || v == "1.0") continue;
        const size_t e = std::find(values.begin(), values.end(), v) - values.begin();
        if (e == values.size()) values.push_back(v);
        uses.push_back({i, e});
    }
    if (depth != 0 || values.size() < kMinPooledLiterals) return 0;

    std::string tables;
    for (size_t e = 0; e < values.size(); e += 4) {
        tables += "\n  highp vec4 litpool_" + std::to_string(e / 4) + " = vec4(";
        for (size_t k = e; k < e + 4; k++) {
            if (k > e) tables += ", ";
            tables += k < values.size() ? values[k] : std::string_view("0.0");
        }
        tables += ");";
    }
    // Back to front, so that the remaining offsets stay valid; `values` points into src, so all
    // text is built before the first change.
    for (auto u = uses.rbegin(); u != uses.rend(); ++u) {
        const Token& tok = t[u->first];
        src.replace(tok.begin, tok.end - tok.begin,
                    "litpool_" + std::to_string(u->second / 4) + "." + "xyzw"[u->second % 4]);
    }
    src.insert(t[body].end, tables);
    return uses.size();
}

namespace {

/**
 * @brief  Find where global functions can be added: before the first statement, after every
 *         #extension directive (those have to come first) and outside of #if blocks
 * @param  src shader source
 * @param  end offset of the shader's first token that isn't a preprocessor directive
 * @return offset of a line start, or npos if there is no such place
 */
size_t globalScopeStart(const std::string& src, size_t end) {
    size_t place = std::string::npos;
    int depth = 0; // open #if blocks
    size_t i = 0;
    while (i < end) {
        if (src.compare(i, 2, "//") == 0) {
            while (i < end && src[i] != '\n') i++;
        } else if (src.compare(i, 2, "/*") == 0) {
            const size_t e = src.find("*/", i + 2);
            i = (e == std::string::npos) ? end : e + 2;
        } else if (src[i] == '#') {
            const size_t start = i;
            while (i < end && src[i] != '\n') {
                if (src[i] == '\\' && i + 1 < end && src[i + 1] == '\n') i++;
                i++;
            }
            std::string_view line = std::string_view(src).substr(start + 1, i - start - 1);
            while (!line.empty() && isspace(static_cast<unsigned char>(line.front()))) {
                line.remove_prefix(1);
            }
            if (line.compare(0, 2, "if") == 0) depth++; // #if, #ifdef, #ifndef
            if (line.compare(0, 5, "endif") == 0) depth--;
            if (line.compare(0, 9, "extension") == 0) place = std::string::npos;
            // The line after a directive outside of all #if blocks is a possible place.
            if (depth == 0 && i < end) place = i + 1;
        } else {
            i++;
        }
    }
    return depth >= 0 ? place : std::string::npos;
}

} // namespace

size_t replaceFloatBitsToUint(std::string& src) {
    static constexpr char kName[] = "floatBitsToUint";
    static constexpr size_t kLen = sizeof(kName) - 1;
    static constexpr char kPrefix[] = "lineage_";
    static constexpr char kFunctions[] =
            "highp uint lineage_floatBitsToUint(highp float v) { return uint(floatBitsToInt(v)); } "
            "highp uvec2 lineage_floatBitsToUint(highp vec2 v) { return uvec2(floatBitsToInt(v)); } "
            "highp uvec3 lineage_floatBitsToUint(highp vec3 v) { return uvec3(floatBitsToInt(v)); } "
            "highp uvec4 lineage_floatBitsToUint(highp vec4 v) { return uvec4(floatBitsToInt(v)); }\n";

    if (src.find(kName) == std::string::npos || src.find("#version 3") == std::string::npos ||
        src.find("lineage_floatBitsToUint") != std::string::npos) {
        return 0;
    }
    const std::vector<Token> t = tokenize(src);
    if (t.empty()) return 0;
    const size_t place = globalScopeStart(src, t[0].begin);
    if (place == std::string::npos) return 0;

    // Whole words everywhere behind that place, so that calls in macros are found too (in
    // comments it makes no difference). Back to front: the remaining offsets stay valid.
    auto isWord = [&](size_t i) {
        return i < src.size() && (isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_');
    };
    std::vector<size_t> calls;
    for (size_t p = src.find(kName); p != std::string::npos; p = src.find(kName, p + kLen)) {
        if ((p > 0 && isWord(p - 1)) || isWord(p + kLen)) continue;
        if (p < place) return 0; // used in a macro in front of the functions
        calls.push_back(p);
    }
    for (auto p = calls.rbegin(); p != calls.rend(); ++p) src.insert(*p, kPrefix);
    if (!calls.empty()) src.insert(place, kFunctions);
    return calls.size();
}

} // namespace gles
} // namespace android
