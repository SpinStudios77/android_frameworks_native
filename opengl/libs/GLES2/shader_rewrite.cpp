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
#include <stdlib.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace android {
namespace gles {

namespace {

// simplifyControlFlow(): a loop or switch that would get deeper by more levels than this stays as it
// is; the driver's time grows quickly with the depth (8 levels: 10 ms more, 24 levels: 1.5 s).
constexpr int kMaxAddedDepth = 12;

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

enum class Kind { Simple, Block, If, Loop, Do, Switch, Label, Break, Continue };

struct Node {
    Kind kind;
    size_t first; // first token
    size_t last;  // one past the last token
    int a = -1;   // If: then-branch; Loop/Do/Switch: body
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
            int n = add(v == "switch" ? Kind::Switch : Kind::Loop, start);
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
        if (v == "case" || v == "default") {
            while (i < t.size() && t[i].text != ":") {
                if (t[i].text == ";" || t[i].text == "{" || t[i].text == "}") return -1;
                i++;
            }
            if (!eat(":")) return -1;
            return add(Kind::Label, start);
        }
        // Anything else (declarations, expressions, return, discard) runs to the next ';' outside
        // parentheses/brackets.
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

/**
 * @brief  Whether a statement contains a break or continue that belongs to the innermost loop or
 *         switch around it
 * @param  nodes all statements
 * @param  idx the statement
 * @param  breaks,continues which of them count
 * @return true if there is one
 */
bool hasJump(const std::vector<Node>& nodes, int idx, bool breaks, bool continues) {
    const Node& n = nodes[idx];
    switch (n.kind) {
        case Kind::Break:
            return breaks;
        case Kind::Continue:
            return continues;
        case Kind::If:
            return hasJump(nodes, n.a, breaks, continues) ||
                    (n.b >= 0 && hasJump(nodes, n.b, breaks, continues));
        case Kind::Block:
            return std::any_of(n.kids.begin(), n.kids.end(),
                               [&](int k) { return hasJump(nodes, k, breaks, continues); });
        case Kind::Switch: // its breaks target itself
            return hasJump(nodes, n.a, false, continues);
        default:
            return false;
    }
}

/** @brief Where text is inserted: in front of a token or behind it. */
struct Place {
    size_t token;
    bool behind;
};

/** @brief A shader whose text is being changed: its statements and what is to be inserted. */
class FlowEditor {
public:
    /** @brief Splits a shader into tokens. @param src the shader, has to stay until apply() */
    explicit FlowEditor(std::string& src) : src(src), t(tokenize(src)) {}

    /**
     * @brief  Parses all functions of the shader
     * @return false if there is something that the parser doesn't know; then nothing may be changed
     */
    bool parse() {
        int depth = 0;
        for (size_t i = 0; i < t.size();) {
            const std::string_view v = t[i].text;
            if (v == "{" && depth == 0 && i > 0 && t[i - 1].text == ")") { // body of a function
                Parser p(t, nodes);
                p.i = i;
                bodies.push_back(p.statement(0));
                if (bodies.back() < 0) return false;
                i = p.i;
                continue;
            }
            if (v == "{") depth++;
            if (v == "}") depth--;
            i++;
        }
        return true;
    }

    /**
     * @brief  Whether there are preprocessor directives inside a statement: then it could look
     *         different from what the parser sees, and only one half of an insertion might remain
     * @param  idx the statement
     * @return true if so
     */
    bool hasDirective(int idx) const {
        return src.find('#', t[nodes[idx].first].begin) < t[nodes[idx].last - 1].end;
    }

    /**
     * @brief  Whether every way through a statement leaves the place it is in
     * @param  idx the statement
     * @param  returns whether return and discard count, too, or only break and continue
     * @return true if nothing after it in its block can run
     */
    bool leaves(int idx, bool returns = false) const {
        const Node& n = nodes[idx];
        switch (n.kind) {
            case Kind::Break:
            case Kind::Continue:
                return true;
            case Kind::If:
                return n.b >= 0 && leaves(n.a, returns) && leaves(n.b, returns);
            case Kind::Block:
                return std::any_of(n.kids.begin(), n.kids.end(),
                                   [&](int k) { return leaves(k, returns); });
            case Kind::Simple:
                return returns && (t[n.first].text == "return" || t[n.first].text == "discard");
            default:
                return false;
        }
    }

    /** @brief Replaces tokens with spaces. @param first,last the first, one past the last */
    void blank(size_t first, size_t last) {
        for (size_t j = t[first].begin; j < t[last - 1].end; j++) {
            if (src[j] != '\n') src[j] = ' ';
        }
    }

    /**
     * @brief Replaces a break or continue
     * @param idx the statement
     * @param text what comes in its place; may be empty
     */
    void replaceJump(int idx, const std::string& text) {
        const Node& n = nodes[idx];
        // A branch without braces needs one statement in its place.
        const std::string_view before = t[n.first - 1].text;
        const bool bare = before == ")" || before == "else";
        blank(n.first, n.last);
        if (bare) {
            insert({n.first, false}, "{ " + text + "}");
        } else if (!text.empty()) {
            insert({n.first, false}, text);
        }
    }

    /**
     * @brief Inserts text. At the same place, what is inserted later goes around what is there: in
     *        front of a token before it, behind a token after it. So inner statements come first.
     * @param place where
     * @param text what
     */
    void insert(Place place, const std::string& text) {
        const Token& token = t[place.token];
        if (place.behind) {
            inserts[token.end].first += text;
        } else {
            inserts[token.begin].second.insert(0, text);
        }
    }

    /** @brief Puts everything into the shader; the editor can't be used after this. */
    void apply() {
        std::string out;
        size_t from = 0;
        for (const auto& [offset, text] : inserts) {
            out.append(src, from, offset - from);
            out += text.first;
            out += text.second;
            from = offset;
        }
        out.append(src, from, std::string::npos);
        src = std::move(out);
    }

    std::string& src;
    const std::vector<Token> t;
    std::vector<Node> nodes;
    std::vector<int> bodies; // of all functions

private:
    // For an offset: what goes behind the token that ends there, and in front of the next one
    std::map<size_t, std::pair<std::string, std::string>> inserts;
};

/**
 * @brief  Takes statements out that can't run because of a break or continue in front of them
 * @param  e the shader
 * @param  idx where to look
 * @return number of places
 */
size_t dropDeadCode(FlowEditor& e, int idx) {
    Node& n = e.nodes[idx];
    size_t count = 0;
    for (size_t j = 0; j + 1 < n.kids.size(); j++) {
        if (!e.leaves(n.kids[j])) continue;
        size_t end = j + 1; // up to the end of the block or the next case of a switch
        while (end < n.kids.size() && e.nodes[n.kids[end]].kind != Kind::Label) end++;
        if (end == j + 1) continue;
        e.blank(e.nodes[n.kids[j + 1]].first, e.nodes[n.kids[end - 1]].last);
        n.kids.erase(n.kids.begin() + j + 1, n.kids.begin() + end);
        count++;
    }
    for (int k : n.kids) count += dropDeadCode(e, k);
    if (n.a >= 0) count += dropDeadCode(e, n.a);
    if (n.b >= 0) count += dropDeadCode(e, n.b);
    return count;
}

/** @brief How the breaks and continues in some statements can be replaced with conditions. */
struct Plan {
    bool continues = true;                               // whether they go, too, not only breaks
    std::string left;                                    // variable that says one was met
    bool leftUsed = false;
    std::vector<std::pair<int, bool>> jumps;             // they, and whether they set the variable
    std::vector<std::pair<Place, std::string>> inserts;  // conditions
};

int unwind(const FlowEditor& e, int idx, bool guarded, Plan& plan);

/**
 * @brief  Works out how the jumps in a list of statements can go: what follows an early exit,
 *         `if (c) { ...; break; } rest`, becomes its else branch. What follows other statements
 *         that contain a jump only runs if the variable plan.left, which the jumps set, is false.
 * @param  e the shader
 * @param  kids the list
 * @param  end where it ends
 * @param  guarded whether something after the list checks the variable
 * @param  plan gets the jumps and the text to insert
 * @return by how many levels the statements get deeper
 */
int unwindList(const FlowEditor& e, const std::vector<int>& kids, Place end, bool guarded,
               Plan& plan) {
    int deepest = 0, open = 0; // open: branches that were opened in front of the current statement
    for (size_t j = 0; j < kids.size(); j++) {
        const Node& k = e.nodes[kids[j]];
        if (!hasJump(e.nodes, kids[j], true, plan.continues)) continue;
        const bool rest = j + 1 < kids.size();
        const bool exit = k.kind == Kind::If && e.leaves(k.a) &&
                (k.b < 0 || !hasJump(e.nodes, k.b, true, plan.continues));
        deepest = std::max(deepest, open + unwind(e, kids[j], guarded || (rest && !exit), plan));
        if (!rest) break;
        const Place next = {e.nodes[kids[j + 1]].first, false};
        if (!exit) {
            plan.inserts.emplace_back(next, "if (!" + plan.left + ") { ");
            plan.leftUsed = true;
        } else if (k.b >= 0) {
            plan.inserts.emplace_back(Place{e.nodes[k.b].first, false}, "{ "); // before the rest
        } else {
            plan.inserts.emplace_back(next, "else { ");
        }
        plan.inserts.emplace_back(end, "} ");
        deepest = std::max(deepest, ++open);
    }
    return deepest;
}

/**
 * @brief  Works out how the jumps in one statement can go, see unwindList()
 * @param  e the shader
 * @param  idx the statement
 * @param  guarded whether something after the statement checks the variable
 * @param  plan gets the jumps and the text to insert
 * @return by how many levels the statement gets deeper; more than kMaxAddedDepth if it can't be done
 */
int unwind(const FlowEditor& e, int idx, bool guarded, Plan& plan) {
    const Node& n = e.nodes[idx];
    switch (n.kind) {
        case Kind::Break:
            plan.jumps.emplace_back(idx, guarded);
            return 0;
        case Kind::Continue:
            if (plan.continues) plan.jumps.emplace_back(idx, guarded);
            return 0;
        case Kind::If: {
            const int a = unwind(e, n.a, guarded, plan);
            return n.b < 0 ? a : std::max(a, unwind(e, n.b, guarded, plan));
        }
        case Kind::Block:
            return unwindList(e, n.kids, {n.last - 1, false}, guarded, plan);
        case Kind::Switch: // only one that replaceSwitches() can't take is still there
            return hasJump(e.nodes, idx, true, plan.continues) ? kMaxAddedDepth + 1 : 0;
        default:
            return 0;
    }
}

/**
 * @brief  Whether a loop only has jumps that the driver can take: `if (c) { ...; break; }` directly
 *         in its body, and one at the end
 * @param  nodes all statements
 * @param  kids the statements of the loop's body
 * @return true if it can stay as it is
 */
bool hasSimpleJumps(const std::vector<Node>& nodes, const std::vector<int>& kids) {
    for (size_t j = 0; j < kids.size(); j++) {
        if (!hasJump(nodes, kids[j], true, true)) continue;
        const Node* n = &nodes[kids[j]];
        if (n->kind == Kind::If && n->b < 0) {
            n = &nodes[n->a];
            if (n->kind == Kind::Block) {
                const int last = n->kids.back();
                if (std::any_of(n->kids.begin(), n->kids.end(),
                                [&](int k) { return k != last && hasJump(nodes, k, true, true); })) {
                    return false;
                }
                n = &nodes[last];
            }
        }
        // Without an if, dropDeadCode() has made sure that it is the last statement.
        if (n->kind != Kind::Break && n->kind != Kind::Continue) return false;
    }
    return true;
}

/**
 * @brief  Writes the loops in a statement without breaks and continues in deeper levels. One that
 *         runs only once, `do { ... } while (false);`, goes. Others get a variable that tells at the
 *         end of the body whether to leave.
 * @param  e the shader
 * @param  idx the statement
 * @param  names number of names used so far
 * @return number of loops changed
 */
size_t simplifyLoops(FlowEditor& e, int idx, size_t& names) {
    const Node& n = e.nodes[idx];
    size_t count = 0;
    for (int k : n.kids) count += simplifyLoops(e, k, names);
    if (n.a >= 0) count += simplifyLoops(e, n.a, names);
    if (n.b >= 0) count += simplifyLoops(e, n.b, names);
    if (n.kind != Kind::Loop && n.kind != Kind::Do) return count;

    const Node& body = e.nodes[n.a];
    const bool once = n.kind == Kind::Do && n.falseCond, block = body.kind == Kind::Block;
    const std::vector<int> kids = block ? body.kids : std::vector<int>{n.a};
    if (once ? !block : hasSimpleJumps(e.nodes, kids)) return count;
    const Place end = {body.last - 1, !block};
    const std::string name = std::to_string(names);
    Plan plan;
    plan.left = "lineage_left" + name;
    if (unwindList(e, kids, end, false, plan) > kMaxAddedDepth ||
        ((!once || !plan.inserts.empty()) && e.hasDirective(idx))) {
        return count;
    }
    names++;
    const std::string leave = "lineage_break" + name;
    const bool leaves = !once && std::any_of(plan.jumps.begin(), plan.jumps.end(), [&](auto& j) {
        return e.nodes[j.first].kind == Kind::Break;
    });
    for (const auto& [jump, set] : plan.jumps) {
        const bool isBreak = leaves && e.nodes[jump].kind == Kind::Break;
        e.replaceJump(jump, (isBreak ? leave + " = true; " : "") +
                                    (set ? plan.left + " = true; " : ""));
    }
    const std::string check = leaves ? "if (" + leave + ") break; " : "";
    if (block) e.insert(end, check); // the closing braces that come now go in front of it
    for (const auto& [place, text] : plan.inserts) e.insert(place, text);
    const std::string variables = (plan.leftUsed ? "bool " + plan.left + " = false; " : "") +
            (leaves ? "bool " + leave + " = false; " : "");
    if (block) {
        if (!variables.empty()) e.insert({body.first, true}, " " + variables);
    } else {
        e.insert({body.first, false}, "{ " + variables);
        e.insert(end, " " + check + "}");
    }
    if (once) {
        e.blank(n.first, n.first + 1);  // do
        e.blank(n.whileTok, n.last);    // while (false);
    }
    return count + 1;
}

/** @brief The statements of a switch behind one or more labels in a row. */
struct Case {
    std::vector<int> labels;
    std::vector<long long> values;  // of the labels
    bool other = false;             // whether one of them is default
    std::vector<int> kids;
};

/**
 * @brief  Reads a label
 * @param  t the shader's tokens
 * @param  n the label, not default
 * @param  value gets its number
 * @param  isUnsigned set if it is an unsigned one
 * @return false if it isn't a plain number
 */
bool labelValue(const std::vector<Token>& t, const Node& n, long long& value, bool& isUnsigned) {
    const bool minus = t[n.first + 1].text == "-";
    const size_t number = n.first + 1 + (minus ? 1 : 0);
    const std::string v(t[number].text);
    if (number + 2 != n.last || !isdigit(static_cast<unsigned char>(v[0]))) return false;
    char* end = nullptr;
    value = strtoll(v.c_str(), &end, 0);
    if (minus) value = -value;
    if (*end == 'u' || *end == 'U') {
        isUnsigned = true;
        end++;
    }
    return *end == '\0';
}

/**
 * @brief  Collects the names of the variables that a statement declares
 * @param  t the shader's tokens
 * @param  n the statement
 * @param  names gets them
 */
void declaredNames(const std::vector<Token>& t, const Node& n, std::set<std::string_view>& names) {
    auto isName = [&](size_t i) {
        const unsigned char c = static_cast<unsigned char>(t[i].text[0]);
        return isalpha(c) || c == '_';
    };
    // `float x`, `highp vec4 x`, `Material x`, but not `x = y`, `f(x)` or `return x`
    if (n.kind != Kind::Simple || n.last - n.first < 3 || !isName(n.first) ||
        !isName(n.first + 1) || t[n.first].text == "return") {
        return;
    }
    int depth = 0;
    for (size_t i = n.first; i + 1 < n.last; i++) {
        const std::string_view v = t[i].text, next = t[i + 1].text;
        if (v == "(" || v == "[") depth++;
        if (v == ")" || v == "]") depth--;
        if (depth == 0 && isName(i) && (next == "=" || next == ";" || next == "," || next == "[")) {
            names.insert(v);
        }
    }
}

/**
 * @brief  Splits a switch into its cases
 * @param  e the shader
 * @param  body the block of the switch
 * @param  isUnsigned gets whether the labels are unsigned
 * @return the cases; empty if that isn't possible: a label isn't a plain number, or a variable that
 *         is declared in one case is used in another
 */
std::vector<Case> splitSwitch(const FlowEditor& e, const Node& body, bool& isUnsigned) {
    std::vector<Case> cases;
    std::set<std::string_view> earlier, current; // variables declared directly in the cases
    isUnsigned = false;
    for (int k : body.kids) {
        const Node& n = e.nodes[k];
        if (n.kind == Kind::Label) {
            if (cases.empty() || !cases.back().kids.empty()) {
                cases.emplace_back();
                earlier.merge(current);
            }
            Case& c = cases.back();
            c.labels.push_back(k);
            if (e.t[n.first].text == "default") {
                c.other = true;
            } else {
                long long value;
                if (!labelValue(e.t, n, value, isUnsigned)) return {};
                c.values.push_back(value);
            }
            continue;
        }
        if (cases.empty()) return {};
        for (size_t i = n.first; i < n.last; i++) {
            if (earlier.count(e.t[i].text.substr(0, e.t[i].text.find('.')))) return {};
        }
        declaredNames(e.t, n, current);
        cases.back().kids.push_back(k);
    }
    return cases;
}

/**
 * @brief  Writes a condition that is true for some values
 * @param  name the variable to check
 * @param  values the values
 * @param  suffix of the numbers, "u" for unsigned ones
 * @return e.g. `name == 1 || (name >= 4 && name <= 9)`: long lists of comparisons cost the linker
 *         seconds
 */
std::string isOneOf(const std::string& name, std::vector<long long> values, const char* suffix) {
    std::sort(values.begin(), values.end());
    std::string out;
    for (size_t i = 0; i < values.size();) {
        size_t j = i;
        while (j + 1 < values.size() && values[j + 1] == values[j] + 1) j++;
        if (j < i + 2) j = i;
        if (!out.empty()) out += " || ";
        const std::string first = std::to_string(values[i]) + suffix;
        if (i == j) {
            out += name + " == " + first;
        } else {
            out += "(" + name + " >= " + first + " && " + name + " <= " +
                    std::to_string(values[j]) + suffix + ")";
        }
        i = j + 1;
    }
    return out;
}

/**
 * @brief  Writes the switches in a statement as separate ifs:
 *         `switch (x) { case 0: case 1: A; break; default: B; }` becomes
 *         `{ int v = (x); { if (v == 0 || v == 1) { A; } if (!(v == 0 || v == 1)) { B; } } }`.
 *         If a case runs into the next one, two variables tell whether one has started or left.
 * @param  e the shader
 * @param  idx the statement
 * @param  names number of names used so far
 * @return number of switches changed
 */
size_t replaceSwitches(FlowEditor& e, int idx, size_t& names) {
    const Node& n = e.nodes[idx];
    size_t count = 0;
    for (int k : n.kids) count += replaceSwitches(e, k, names);
    if (n.a >= 0) count += replaceSwitches(e, n.a, names);
    if (n.b >= 0) count += replaceSwitches(e, n.b, names);
    if (n.kind != Kind::Switch || e.nodes[n.a].kind != Kind::Block || e.hasDirective(idx)) {
        return count;
    }
    const Node& body = e.nodes[n.a];
    bool isUnsigned = false;
    const std::vector<Case> cases = splitSwitch(e, body, isUnsigned);
    if (cases.empty() || cases.back().kids.empty()) return count;

    std::vector<long long> others; // values of the cases without default
    bool runsOn = false;           // whether a case runs into the next one
    for (size_t i = 0; i < cases.size(); i++) {
        const Case& c = cases[i];
        if (!c.other) others.insert(others.end(), c.values.begin(), c.values.end());
        runsOn = runsOn || (i + 1 < cases.size() && !e.leaves(c.kids.back(), true));
    }
    const std::string name = std::to_string(names), value = "lineage_case" + name;
    const std::string started = "lineage_started" + name;
    const char* suffix = isUnsigned ? "u" : "";
    Plan plan;
    plan.continues = false;
    plan.left = "lineage_left" + name;
    plan.leftUsed = runsOn;
    for (const Case& c : cases) {
        const Place end = {e.nodes[c.kids.back()].last - 1, true};
        if (unwindList(e, c.kids, end, runsOn, plan) > kMaxAddedDepth) return count;
    }
    names++;
    for (const auto& [jump, set] : plan.jumps) {
        e.replaceJump(jump, set ? plan.left + " = true; " : "");
    }
    for (const auto& [place, text] : plan.inserts) e.insert(place, text);
    for (const Case& c : cases) {
        std::string condition = isOneOf(value, c.other ? others : c.values, suffix);
        if (c.other) condition = condition.empty() ? "true" : "!(" + condition + ")";
        std::string head = "if (" + condition + ") { ";
        if (runsOn) {
            head = "if (!" + plan.left + " && (" + started + " || " + condition + ")) { " +
                    started + " = true; ";
        }
        for (int l : c.labels) e.blank(e.nodes[l].first, e.nodes[l].last);
        e.insert({e.nodes[c.kids.front()].first, false}, head);
        e.insert({e.nodes[c.kids.back()].last - 1, true}, " }");
    }
    e.blank(n.first, n.first + 1); // switch
    e.insert({n.first, false},
             std::string("{ highp ") + (isUnsigned ? "uint " : "int ") + value + " = ");
    e.insert({body.first - 1, true},
             std::string("; ") + (runsOn ? "bool " + started + " = false; " : "") +
                     (plan.leftUsed ? "bool " + plan.left + " = false; " : ""));
    e.insert({n.last - 1, true}, " }");
    return count + 1;
}

/**
 * @brief  Whether a preprocessor directive contains a break or continue: a macro with one could be
 *         used inside a loop, where the parser takes it for some other statement
 * @param  src the shader
 * @return true if there is one
 */
bool directivesJump(const std::string& src) {
    for (size_t i = src.find('#'); i != std::string::npos; i = src.find('#', i)) {
        size_t end = i;
        while (end < src.size() && src[end] != '\n') {
            if (src[end] == '\\' && end + 1 < src.size() && src[end + 1] == '\n') end++;
            end++;
        }
        const std::string_view line = std::string_view(src).substr(i, end - i);
        if (line.find("break") != std::string_view::npos ||
            line.find("continue") != std::string_view::npos) {
            return true;
        }
        i = end;
    }
    return false;
}

} // namespace

size_t simplifyControlFlow(std::string& src) {
    if (directivesJump(src)) return 0;
    size_t total = 0, names = 0;
    // The ifs that switches become can contain a continue: loops come second.
    for (const bool switches : {true, false}) {
        if (switches && src.find("switch") == std::string::npos) continue;
        FlowEditor e(src);
        if (!e.parse()) return total;
        for (int body : e.bodies) {
            // Without what can't run, a statement that always leaves is the last one of its block.
            if (!e.hasDirective(body)) total += dropDeadCode(e, body);
            total += switches ? replaceSwitches(e, body, names) : simplifyLoops(e, body, names);
        }
        e.apply();
    }
    return total;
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
        case Kind::Switch:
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
        case Kind::Switch:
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

namespace {

/** @brief What the arguments and the result of a function look like. */
enum class Shape {
    kOne,       // genType f(genType)
    kTwo,       // genType f(genType, genType)
    kRefract,   // genType f(genType, genType, float)
    kBool,      // genBType f(genType)
    kFetch,     // gvec4 f(gsampler, ivec, int)
};

/** @brief The functions that the Adreno 3xx compiler can't give a uniform block member. */
constexpr std::pair<std::string_view, Shape> kOperandFunctions[] = {
        {"acos", Shape::kOne},      {"asin", Shape::kOne},     {"cos", Shape::kOne},
        {"cosh", Shape::kOne},      {"exp", Shape::kOne},      {"exp2", Shape::kOne},
        {"inversesqrt", Shape::kOne}, {"isinf", Shape::kBool}, {"isnan", Shape::kBool},
        {"log", Shape::kOne},       {"log2", Shape::kOne},     {"pow", Shape::kTwo},
        {"refract", Shape::kRefract}, {"sin", Shape::kOne},    {"sinh", Shape::kOne},
        {"sqrt", Shape::kOne},      {"tan", Shape::kOne},      {"tanh", Shape::kOne},
        {"texelFetch", Shape::kFetch},
};

/**
 * @brief  The text of the functions that stand in for one of kOperandFunctions
 * @param  name the function
 * @param  shape its arguments and result
 * @return GLSL, one function for each type it exists for
 */
std::string operandFunctions(std::string_view name, Shape shape) {
    const std::string n(name);
    std::string out;
    if (shape == Shape::kFetch) {
        for (const char* g : {"", "i", "u"}) {
            for (const auto& [sampler, coord] : {std::pair{"sampler2D", "ivec2"},
                                                 std::pair{"sampler3D", "ivec3"},
                                                 std::pair{"sampler2DArray", "ivec3"}}) {
                out += std::string("highp ") + g + "vec4 lineage_" + n + "(highp " + g + sampler +
                        " s, highp " + coord + " a, highp int b) { return " + n + "(s, a, b); } ";
            }
        }
        return out + "\n";
    }
    static constexpr const char* kTypes[] = {"float", "vec2", "vec3", "vec4"};
    static constexpr const char* kBools[] = {"bool", "bvec2", "bvec3", "bvec4"};
    for (int i = 0; i < 4; i++) {
        const std::string p = std::string("highp ") + kTypes[i];
        out += (shape == Shape::kBool ? std::string(kBools[i]) : p) + " lineage_" + n + "(" + p + " a";
        if (shape == Shape::kTwo || shape == Shape::kRefract) out += ", " + p + " b";
        if (shape == Shape::kRefract) out += ", highp float c";
        out += ") { return " + n + "(a";
        if (shape == Shape::kTwo || shape == Shape::kRefract) out += ", b";
        if (shape == Shape::kRefract) out += ", c";
        out += "); } ";
    }
    return out + "\n";
}

/**
 * @brief  Names under which the members of a shader's uniform blocks can be used: the instance name
 *         of a block, or the names of its members if it has none
 * @param  t tokens of the shader
 * @return the names, empty if there are no uniform blocks
 */
std::set<std::string_view> uniformBlockNames(const std::vector<Token>& t) {
    std::set<std::string_view> names;
    for (size_t i = 0; i + 2 < t.size(); i++) {
        if (t[i].text != "uniform" || t[i + 2].text != "{") continue;
        std::vector<std::string_view> members;
        size_t k = i + 3;
        for (; k < t.size() && t[k].text != "}"; k++) {
            // A name is what stands before the ';', ',' or '[' of a declaration.
            if (k + 1 < t.size() &&
                (t[k + 1].text == ";" || t[k + 1].text == "," || t[k + 1].text == "[") &&
                (isalpha(static_cast<unsigned char>(t[k].text[0])) || t[k].text[0] == '_')) {
                members.push_back(t[k].text);
            }
        }
        if (k + 1 >= t.size()) break;
        if (t[k + 1].text == ";") {
            names.insert(members.begin(), members.end());
        } else {
            names.insert(t[k + 1].text);
        }
        i = k;
    }
    return names;
}

} // namespace

size_t copyUniformBlockOperands(std::string& src) {
    if (src.find("#version 3") == std::string::npos) return 0; // no uniform blocks before ES 3.00
    const std::vector<Token> t = tokenize(src);
    if (t.empty()) return 0;
    const std::set<std::string_view> names = uniformBlockNames(t);
    if (names.empty()) return 0;
    const size_t place = globalScopeStart(src, t[0].begin);
    if (place == std::string::npos) return 0;

    std::vector<size_t> calls; // offsets, in ascending order
    std::set<std::string_view> used;
    for (size_t i = 0; i + 1 < t.size(); i++) {
        if (t[i + 1].text != "(") continue;
        const auto f = std::find_if(std::begin(kOperandFunctions), std::end(kOperandFunctions),
                                    [&](const auto& e) { return e.first == t[i].text; });
        if (f == std::end(kOperandFunctions)) continue;
        // Other calls stay as they are, also because those with constant arguments may be
        // needed as constants.
        int depth = 0;
        bool member = false;
        for (size_t k = i + 1; k < t.size(); k++) {
            const std::string_view v = t[k].text;
            if (v == "(") depth++;
            if (v == ")" && --depth == 0) break;
            member = member || names.count(v.substr(0, v.find('.'))) > 0;
        }
        if (depth != 0) return 0;
        if (member) {
            calls.push_back(t[i].begin);
            used.insert(f->first);
        }
    }
    if (calls.empty()) return 0;

    std::string functions;
    for (const auto& [name, shape] : kOperandFunctions) {
        if (used.count(name)) functions += operandFunctions(name, shape);
    }
    // Back to front: the remaining offsets stay valid (and the tokens' text isn't used any more).
    for (auto p = calls.rbegin(); p != calls.rend(); ++p) src.insert(*p, "lineage_");
    src.insert(place, functions);
    return calls.size();
}

namespace {

// replaceConstantTables(): tables with more numbers than this stay as they are, the compiler mixes
// them up in the function, too.
constexpr size_t kMaxTableNumbers = 256;

/** @brief Text that takes the place of some tokens. */
struct TableEdit {
    size_t begin; // in the source; edits don't overlap
    size_t end;
    std::string text;
};

/** @brief  Whether a word is a type that a table can have. @param v the word @return true if so */
bool isTableType(std::string_view v) {
    static const std::set<std::string_view> kTypes = {
            "float", "vec2",  "vec3",  "vec4",  "int",   "ivec2", "ivec3", "ivec4",
            "uint",  "uvec2", "uvec3", "uvec4", "bool",  "bvec2", "bvec3", "bvec4",
            "mat2",  "mat3",  "mat4",  "mat2x3", "mat2x4", "mat3x2", "mat3x4", "mat4x2",
            "mat4x3", "mat2x2", "mat3x3", "mat4x4"};
    return kTypes.count(v) > 0;
}

/** @brief  Whether a token is a name or keyword. @param v the token @return true if so */
bool isWord(std::string_view v) {
    return !v.empty() && (isalpha(static_cast<unsigned char>(v[0])) || v[0] == '_');
}

/**
 * @brief  Text of some tokens without comments and line breaks
 * @param  src the shader
 * @param  t its tokens
 * @param  first,last the first one, one past the last
 * @return the text; tokens that touched each other still do (1.0e-5 is three tokens)
 */
std::string plainText(const std::string& src, const std::vector<Token>& t, size_t first,
                      size_t last) {
    std::string out;
    for (size_t i = first; i < last; i++) {
        if (i > first && t[i].begin != t[i - 1].end) out += ' ';
        out.append(src, t[i].begin, t[i].end - t[i].begin);
    }
    return out;
}

/**
 * @brief  A choice between values as nested ?:, so that none of the choices is far away
 * @param  values all values
 * @param  first,last the first one to choose from, one past the last
 * @return the expression; the number is in "i"
 */
std::string chooseValue(const std::vector<std::string>& values, size_t first, size_t last) {
    if (last - first == 1) return "(" + values[first] + ")";
    const size_t middle = (first + last + 1) / 2;
    return "(i < " + std::to_string(middle) + " ? " + chooseValue(values, first, middle) + " : " +
            chooseValue(values, middle, last) + ")";
}

/** @brief Names of all macros. @param src the shader @return what the lines with #define define */
std::set<std::string> macroNames(const std::string& src) {
    std::set<std::string> out;
    for (size_t i = src.find("define"); i != std::string::npos; i = src.find("define", i + 6)) {
        size_t b = i + 6;
        while (b < src.size() && (src[b] == ' ' || src[b] == '\t')) b++;
        size_t e = b;
        while (e < src.size() && (isalnum(static_cast<unsigned char>(src[e])) || src[e] == '_')) {
            e++;
        }
        if (e > b) out.insert(src.substr(b, e - b));
    }
    return out;
}

/**
 * @brief  Names of functions that can change what they are given
 * @param  t tokens of the shader
 * @return those of GLSL ES and those of the shader with out or inout parameters
 */
std::set<std::string_view> changingFunctions(const std::vector<Token>& t) {
    std::set<std::string_view> out = {"modf",       "frexp",         "uaddCarry",
                                      "usubBorrow", "umulExtended",  "imulExtended"};
    for (size_t i = 0; i + 1 < t.size(); i++) {
        if (!isWord(t[i].text) || t[i + 1].text != "(") continue;
        for (size_t j = i + 2; j < t.size() && t[j].text != ")" && t[j].text != "("; j++) {
            if (t[j].text == "out" || t[j].text == "inout") out.insert(t[i].text);
        }
    }
    return out;
}

/**
 * @brief  Function that a token is in the brackets of
 * @param  t tokens of the shader
 * @param  i the token
 * @return the word in front of the innermost open "(", empty if there is none
 */
std::string_view callAround(const std::vector<Token>& t, size_t i) {
    int depth = 0;
    while (i-- > 1) {
        const std::string_view v = t[i].text;
        if (v == ")" || v == "]") depth++;
        if ((v == "(" || v == "[") && depth-- == 0) return v == "(" ? t[i - 1].text : "";
        if (v == ";" || v == "{" || v == "}") break;
    }
    return "";
}

/** @brief A table: a constant array, or one that nobody changes after its declaration. */
struct Table {
    std::string_view name;
    std::string precision; // "highp " etc., empty for the default one
    std::string_view type;
    std::vector<std::string> values;
    size_t next; // the token after the declaration
};

/**
 * @brief  Reads the declaration of a table: `[const] [precision] type name[] = type[](...);` or
 *         `[const] [precision] type[] name = type[](...);`
 * @param  src the shader
 * @param  t its tokens
 * @param  i the first token of a statement
 * @param  known names that mean the same everywhere: global constants and macros
 * @param  table gets the table
 * @return false if there is none, or if its values aren't constants that are known everywhere
 */
bool readTable(const std::string& src, const std::vector<Token>& t, size_t i,
               const std::set<std::string>& known, Table& table) {
    const size_t start = i, n = t.size();
    const auto is = [&](std::string_view v) { return i < n && t[i].text == v; };
    const auto brackets = [&] { // [] or [size]
        if (!is("[")) return false;
        while (i < n && t[i].text != "]") i++;
        return ++i < n;
    };
    if (is("const")) i++;
    table.precision.clear();
    if (is("highp") || is("mediump") || is("lowp")) table.precision = std::string(t[i++].text) + " ";
    if (i >= n || !isTableType(t[i].text)) return false;
    table.type = t[i++].text;
    const bool early = is("[");
    if (early && !brackets()) return false;
    if (i >= n || !isWord(t[i].text)) return false;
    table.name = t[i++].text;
    if (!early && !brackets()) return false;
    if (!is("=")) return false;
    i++;
    if (!is(table.type)) return false;
    i++;
    if (!brackets() || !is("(")) return false;
    const size_t open = i++;
    int depth = 1;
    size_t value = i;
    table.values.clear();
    for (; i < n && depth > 0; i++) {
        const std::string_view v = t[i].text;
        if (v == "(" || v == "[") depth++;
        if (v == ")" || v == "]") depth--;
        if ((v == "," && depth == 1) || depth == 0) {
            if (i == value) return false;
            table.values.push_back(plainText(src, t, value, i));
            value = i + 1;
        } else if (isWord(v) && !isTableType(v) && v != "true" && v != "false" &&
                   !(i + 1 < n && t[i + 1].text == "(") && !known.count(std::string(v))) {
            return false; // could be a variable, or a constant that only this function knows
        } else if (v == ";" || v == "{" || v == "}") {
            return false;
        }
    }
    if (depth || !is(";")) return false;
    if (src.find('#', t[start].begin) < t[i].end) return false; // depends on the preprocessor
    table.next = i + 1;
    size_t numbers = table.values.size(); // vec3: 3, mat2x4: 8, mat3: 9
    const size_t digit = table.type.find_first_of("234");
    if (digit != std::string_view::npos) {
        const size_t columns = table.type[digit] - '0', last = table.type.back() - '0';
        numbers *= table.type[0] == 'm' ? columns * last : columns;
    }
    return i > open && table.values.size() >= 2 && numbers <= kMaxTableNumbers;
}

} // namespace

size_t replaceConstantTables(std::string& src) {
    if (src.find("#version 3") == std::string::npos || src.find('[') == std::string::npos) return 0;
    const std::vector<Token> t = tokenize(src);
    std::set<std::string> known = macroNames(src);
    const std::set<std::string_view> changing = changingFunctions(t);
    std::set<std::string_view> constants; // all, also those of functions
    for (size_t i = 0; i < t.size(); i++) {
        for (size_t j = i + 1; t[i].text == "const" && j < t.size() && t[j].text != ";"; j++) {
            if (t[j].text != "=" && t[j].text != "[") continue;
            if (isWord(t[j - 1].text) && !isTableType(t[j - 1].text)) constants.insert(t[j - 1].text);
            if (t[j].text == "=") break;
        }
    }
    std::vector<TableEdit> edits;
    size_t count = 0, function = 0; // the first token of the global declaration that i is in
    int depth = 0, round = 0;
    for (size_t i = 0; i < t.size(); i++) {
        const std::string_view v = t[i].text;
        if (v == "{") depth++;
        if (v == "}") depth--;
        if (v == "(") round++;
        if (v == ")") round--;
        if (i > 0 && depth == 0 && round == 0 && (t[i - 1].text == ";" || t[i - 1].text == "}")) {
            function = i;
        }
        const bool begins = round == 0 &&
                (i == 0 || t[i - 1].text == ";" || t[i - 1].text == "{" || t[i - 1].text == "}");
        if (!begins) continue;
        if (depth == 0 && v == "const") { // const type name = ...
            for (size_t j = i + 1; j < t.size() && t[j].text != ";"; j++) {
                if (t[j].text == "=" || t[j].text == "[") {
                    if (isWord(t[j - 1].text)) known.insert(std::string(t[j - 1].text));
                    break;
                }
            }
        }
        Table table;
        if (!readTable(src, t, i, known, table)) continue;

        /* All places that read an entry, up to the end of the block that the table is in. */
        const std::string call = "lineage_table" + std::to_string(count);
        std::vector<TableEdit> reads;
        bool good = true;
        int level = 0;
        for (size_t j = table.next; j < t.size() && level >= 0 && good; j++) {
            if (t[j].text == "{") level++;
            if (t[j].text == "}") level--;
            if (t[j].text != table.name) continue;
            const std::string_view before = t[j - 1].text;
            if ((isWord(before) && before != "return" && before != "else" && before != "in") ||
                before == "]") {
                good = false; // another variable with this name
                break;
            }
            if (j + 1 >= t.size() || t[j + 1].text != "[") {
                good = v == "const"; // as a whole; a variable might be changed there
                continue;
            }
            size_t end = j + 2;
            for (int inner = 1; end < t.size(); end++) {
                if (t[end].text == "[") inner++;
                if (t[end].text == "]" && --inner == 0) break;
            }
            if (end + 1 >= t.size()) {
                good = false;
                break;
            }
            if (v != "const") {
                /* Only if it is read: not a[i] = x, a[i].x += y, a[i]++, f(a[i]). */
                size_t k = end + 1;
                while (k < t.size() && t[k].text == "[") {
                    while (k < t.size() && t[k].text != "]") k++;
                    k++;
                }
                if (k < t.size() && t[k].text[0] == '.') k++;
                const std::string_view a = k < t.size() ? t[k].text : "";
                const std::string_view b = k + 1 < t.size() ? t[k + 1].text : "";
                const bool changes = (a == "=" && b != "=") ||
                        ((a == "+" || a == "-") && (b == a || b == "=")) ||
                        ((a == "*" || a == "/" || a == "%" || a == "&" || a == "|" || a == "^") &&
                         b == "=") ||
                        ((a == "<" || a == ">") && b == a && k + 2 < t.size() &&
                         t[k + 2].text == "=") ||
                        ((before == "+" || before == "-") && j >= 2 && t[j - 2].text == before) ||
                        ((before == "(" || before == ",") && (a == ")" || a == ",") &&
                         changing.count(callAround(t, j)));
                if (changes) {
                    good = false;
                    break;
                }
            }
            /* a[3] is right already, and a function's result isn't a constant any more. */
            size_t statement = j;
            while (statement > 0 && t[statement - 1].text != ";" && t[statement - 1].text != "{" &&
                   t[statement - 1].text != "}") {
                statement--;
            }
            const bool fixed = std::all_of(t.begin() + j + 2, t.begin() + end, [&](const Token& x) {
                return !isWord(x.text) || constants.count(x.text);
            });
            if (fixed || t[statement].text == "const") continue;
            reads.push_back({t[j].begin, t[j + 1].end, call + "(int("});
            reads.push_back({t[end].begin, t[end].end, "))"});
        }
        if (!good || reads.empty()) continue;

        const size_t place = depth == 0 ? t[table.next - 1].end : t[function].begin;
        edits.push_back({place, place,
                         " " + table.precision + std::string(table.type) + " " + call +
                                 "(highp int i) { return " +
                                 chooseValue(table.values, 0, table.values.size()) + "; } "});
        edits.insert(edits.end(), reads.begin(), reads.end());
        count++;
    }
    std::stable_sort(edits.begin(), edits.end(),
                     [](const TableEdit& a, const TableEdit& b) { return a.begin > b.begin; });
    for (const TableEdit& e : edits) src.replace(e.begin, e.end - e.begin, e.text);
    return count;
}

namespace {

/** @brief A whole number in a shader. */
struct IntegerLiteral {
    uint32_t bits;
    bool isUnsigned;
};

/**
 * @brief  Reads a whole number
 * @param  v a token
 * @param  out gets the number
 * @return false if it's something else, or too large
 */
bool readInteger(std::string_view v, IntegerLiteral& out) {
    if (v.empty() || !isdigit(static_cast<unsigned char>(v[0]))) return false;
    out.isUnsigned = v.back() == 'u' || v.back() == 'U';
    if (out.isUnsigned) v.remove_suffix(1);
    const bool hex = v.size() > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
    const int base = hex ? 16 : v.size() > 1 && v[0] == '0' ? 8 : 10;
    uint64_t value = 0;
    for (const char c : v.substr(hex ? 2 : 0)) {
        const int digit = isdigit(static_cast<unsigned char>(c)) ? c - '0'
                : isxdigit(static_cast<unsigned char>(c))        ? (c | 32) - 'a' + 10
                                                                 : 99;
        if (digit >= base) return false; // 1.5, 1e9
        value = value * base + digit;
        if (value > UINT32_MAX) return false;
    }
    out.bits = static_cast<uint32_t>(value);
    return true;
}

/** @brief  Whether a float has room for a number. @param bits the number @return true if so */
bool fitsFloat(uint32_t bits) {
    return static_cast<uint64_t>(static_cast<float>(bits)) == bits;
}

/**
 * @brief  An expression for a number that keeps all its bits
 * @param  bits the number
 * @param  isUnsigned its type: uint or int
 * @return the text
 */
std::string exactInteger(uint32_t bits, bool isUnsigned) {
    return std::string(isUnsigned ? "floatBitsToUint" : "floatBitsToInt") + "(uintBitsToFloat(" +
            std::to_string(bits) + "u))";
}

/**
 * @brief  Finds the numbers in a piece of a shader that have to be written differently
 * @param  t its tokens
 * @param  edits gets the changes, in order
 * @param  names constants with such numbers: uses of them are replaced, too
 * @return nothing
 */
void planIntegers(const std::vector<Token>& t, std::vector<TableEdit>& edits,
                  std::map<std::string_view, IntegerLiteral>& names) {
    size_t statement = 0;
    int square = 0;
    for (size_t i = 0; i < t.size(); i++) {
        const std::string_view v = t[i].text, before = i ? t[i - 1].text : "";
        if (i && (before == ";" || before == "{" || before == "}")) statement = i;
        if (v == "[") square++;
        if (v == "]") square--;
        const std::string_view first = t[statement].text;
        const auto at = [&](size_t j) { return j < t.size() ? t[j].text : std::string_view(); };
        IntegerLiteral n{};
        if (first == "const" && i == statement) {
            /* const [precision] uint K = 2654435769u; */
            size_t j = i + 1;
            if (at(j) == "highp" || at(j) == "mediump" || at(j) == "lowp") j++;
            if ((at(j) == "uint" || at(j) == "int") && isWord(at(j + 1)) && at(j + 2) == "=" &&
                readInteger(at(j + 3), n) && at(j + 4) == ";" && !fitsFloat(n.bits)) {
                n.isUnsigned = at(j) == "uint";
                names[t[j + 1].text] = n;
            }
        }
        /* These have to stay constants. */
        const bool constant = first == "const" || first == "layout" || first == "case" || square > 0;
        /* uint(-7) and uint(~0) become 0, uint(0xFFFFFFFF) isn't accepted. */
        if (v == "uint" && at(i + 1) == "(" && !constant) {
            const bool minus = at(i + 2) == "-", inverse = at(i + 2) == "~";
            const size_t j = i + 2 + (minus || inverse);
            if (readInteger(at(j), n) && at(j + 1) == ")" &&
                ((minus && n.bits) || inverse || n.bits > INT32_MAX || !fitsFloat(n.bits))) {
                const uint32_t bits = minus ? 0u - n.bits : inverse ? ~n.bits : n.bits;
                edits.push_back({t[i].begin, t[j + 1].end, exactInteger(bits, true)});
                i = j + 1;
                continue;
            }
        }
        if (readInteger(v, n)) {
            if (constant) {
                if (!n.isUnsigned && n.bits > INT32_MAX) {
                    edits.push_back({t[i].begin, t[i].end, "int(" + std::string(v) + "u)"});
                }
            } else if (!fitsFloat(n.bits) || (!n.isUnsigned && n.bits > INT32_MAX)) {
                edits.push_back({t[i].begin, t[i].end, exactInteger(n.bits, n.isUnsigned)});
            }
            continue;
        }
        const auto k = names.find(v);
        if (k == names.end() || constant) continue;
        if (isWord(before) && before != "return" && before != "else" && before != "in") {
            names.erase(k); // another variable with this name
            continue;
        }
        edits.push_back({t[i].begin, t[i].end, exactInteger(k->second.bits, k->second.isUnsigned)});
    }
}

} // namespace

size_t keepIntegerLiterals(std::string& src) {
    if (src.find("#version 3") == std::string::npos) return 0;
    std::vector<TableEdit> edits;
    std::map<std::string_view, IntegerLiteral> names;
    planIntegers(tokenize(src), edits, names);
    /* The same in macros, unless #if could need them as numbers. */
    const bool conditions = src.find("#if ") != std::string::npos || src.find("#elif") != std::string::npos;
    for (size_t i = src.find("#define "); i != std::string::npos && !conditions;
         i = src.find("#define ", i + 8)) {
        const size_t end = std::min(src.find('\n', i), src.size());
        const std::string line = src.substr(i + 8, end - i - 8);
        std::vector<TableEdit> inside;
        std::map<std::string_view, IntegerLiteral> none;
        planIntegers(tokenize(line), inside, none);
        for (TableEdit& e : inside) {
            edits.push_back({e.begin + i + 8, e.end + i + 8, std::move(e.text)});
        }
    }
    std::sort(edits.begin(), edits.end(),
              [](const TableEdit& a, const TableEdit& b) { return a.begin > b.begin; });
    for (const TableEdit& e : edits) src.replace(e.begin, e.end - e.begin, e.text);
    return edits.size();
}

size_t dropUnknownPragmas(std::string& src) {
    size_t count = 0;
    for (size_t i = 0; i < src.size();) {
        size_t end = src.find('\n', i);
        if (end == std::string::npos) end = src.size();
        size_t p = src.find_first_not_of(" \t\r", i);
        if (p < end && src[p] == '#') {
            p = src.find_first_not_of(" \t", p + 1);
            if (p < end && src.compare(p, 6, "pragma") == 0) {
                const std::string_view rest = std::string_view(src).substr(p + 6, end - p - 6);
                if (rest.find("STDGL") == std::string_view::npos &&
                    (rest.empty() || rest.back() != '\\')) {
                    for (size_t j = i; j < end; j++) src[j] = ' ';
                    count++;
                }
            }
        }
        i = end + 1;
    }
    return count;
}

} // namespace gles
} // namespace android
