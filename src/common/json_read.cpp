#include "common/json_read.h"

#include <charconv>
#include <cmath>
#include <format>
#include <utility>

#include "common/bytes.h"

namespace ttyd {

const JsonValue* JsonValue::find(std::string_view name) const {
    if (kind != Kind::Object) return nullptr;
    for (const auto& [k, v] : object)
        if (k == name) return &v;
    return nullptr;
}

std::string JsonValue::string_or(std::string_view name, std::string fallback) const {
    const JsonValue* v = find(name);
    return v && v->kind == Kind::String ? v->string : fallback;
}

double JsonValue::number_or(std::string_view name, double fallback) const {
    const JsonValue* v = find(name);
    return v && v->kind == Kind::Number ? v->number : fallback;
}

bool JsonValue::bool_or(std::string_view name, bool fallback) const {
    const JsonValue* v = find(name);
    return v && v->kind == Kind::Bool ? v->boolean : fallback;
}

namespace {

struct Parser {
    std::string_view text;
    size_t at = 0;
    std::string error;

    bool fail(const std::string& why) {
        if (!error.empty()) return false;
        size_t line = 1, column = 1;
        for (size_t i = 0; i < at && i < text.size(); ++i) {
            if (text[i] == '\r' || text[i] == '\n') {
                if (text[i] == '\r' && i + 1 < at && text[i + 1] == '\n') ++i;
                ++line;
                column = 1;
            } else {
                if (static_cast<u8>(text[i]) >= 0x80) {
                    const size_t length = utf8_scalar_size(text.substr(i));
                    if (length) i += length - 1;
                }
                ++column;
            }
        }
        error = std::format("line {}, column {}: {}", line, column, why);
        return false;
    }
    void skip() {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r')) ++at;
    }
    bool literal(std::string_view word) {
        if (text.substr(at, word.size()) != word) return false;
        at += word.size();
        return true;
    }
    static void put_utf8(std::string& out, unsigned code) {
        if (code < 0x80) {
            out += static_cast<char>(code);
        } else if (code < 0x800) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else if (code < 0x10000) {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (code >> 18));
            out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }
    bool hex4(unsigned& code) {
        code = 0;
        if (text.size() - at < 4) return fail("a \\u escape is cut short");
        for (int i = 0; i < 4; ++i) {
            const char c = text[at++];
            code <<= 4;
            if (c >= '0' && c <= '9') code |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') code |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') code |= static_cast<unsigned>(c - 'A' + 10);
            else {
                --at;
                return fail("a \\u escape needs four hex digits");
            }
        }
        return true;
    }
    bool string(std::string& out) {
        ++at;  // the opening quote
        out.clear();
        while (at < text.size()) {
            const char c = text[at++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) {
                --at;
                return fail("a control character in a string");
            }
            if (static_cast<u8>(c) >= 0x80) {
                --at;
                const size_t length = utf8_scalar_size(text.substr(at));
                if (!length) return fail("invalid UTF-8 in a string");
                out.append(text.substr(at, length));
                at += length;
                continue;
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at >= text.size()) break;
            const char e = text[at++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned code;
                    if (!hex4(code)) return false;
                    if (code >= 0xD800 && code < 0xDC00) {  // a surrogate pair
                        unsigned low;
                        if (text.substr(at, 2) != "\\u") return fail("a high surrogate without a low one");
                        at += 2;
                        if (!hex4(low)) return false;
                        if (low < 0xDC00 || low > 0xDFFF) return fail("a high surrogate without a low one");
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    } else if (code >= 0xDC00 && code <= 0xDFFF) return fail("an isolated low surrogate");
                    put_utf8(out, code);
                    break;
                }
                default:
                    --at;
                    return fail("an unknown escape in a string");
            }
        }
        return fail("a string that never ends");
    }
    bool value(JsonValue& out, int depth) {
        skip();
        if (at >= text.size()) return fail("a value was expected");
        const char c = text[at];
        if (depth >= 64 && (c == '{' || c == '[')) return fail("nested more than 64 levels deep");
        if (c == '{') {
            ++at;
            out.kind = JsonValue::Kind::Object;
            skip();
            if (at < text.size() && text[at] == '}') {
                ++at;
                return true;
            }
            for (;;) {
                skip();
                if (at >= text.size() || text[at] != '"') return fail("a member name was expected");
                std::string name;
                if (!string(name)) return false;
                skip();
                if (at >= text.size() || text[at] != ':') return fail("':' was expected");
                ++at;
                JsonValue member;
                if (!value(member, depth + 1)) return false;
                out.object.emplace_back(std::move(name), std::move(member));
                skip();
                if (at < text.size() && text[at] == ',') {
                    ++at;
                    continue;
                }
                if (at < text.size() && text[at] == '}') {
                    ++at;
                    return true;
                }
                return fail("',' or '}' was expected");
            }
        }
        if (c == '[') {
            ++at;
            out.kind = JsonValue::Kind::Array;
            skip();
            if (at < text.size() && text[at] == ']') {
                ++at;
                return true;
            }
            for (;;) {
                JsonValue element;
                if (!value(element, depth + 1)) return false;
                out.array.push_back(std::move(element));
                skip();
                if (at < text.size() && text[at] == ',') {
                    ++at;
                    continue;
                }
                if (at < text.size() && text[at] == ']') {
                    ++at;
                    return true;
                }
                return fail("',' or ']' was expected");
            }
        }
        if (c == '"') {
            out.kind = JsonValue::Kind::String;
            return string(out.string);
        }
        if (literal("true")) {
            out.kind = JsonValue::Kind::Bool;
            out.boolean = true;
            return true;
        }
        if (literal("false")) {
            out.kind = JsonValue::Kind::Bool;
            return true;
        }
        if (literal("null")) {
            out.kind = JsonValue::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = at;
            if (text[at] == '-') ++at;
            const auto digit = [&] { return at < text.size() && text[at] >= '0' && text[at] <= '9'; };
            if (!digit()) return fail("a digit was expected");
            if (text[at] == '0') ++at;
            else while (digit()) ++at;
            if (at < text.size() && text[at] == '.') {
                ++at;
                if (!digit()) return fail("a digit was expected after the decimal point");
                while (digit()) ++at;
            }
            if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
                ++at;
                if (at < text.size() && (text[at] == '+' || text[at] == '-')) ++at;
                if (!digit()) return fail("a digit was expected in the exponent");
                while (digit()) ++at;
            }
            double number = 0;
            const auto [end, ec] = std::from_chars(text.data() + start, text.data() + at, number);
            if (ec != std::errc() || end != text.data() + at || !std::isfinite(number)) {
                at = start;
                return fail("a malformed number");
            }
            out.kind = JsonValue::Kind::Number;
            out.number = number;
            return true;
        }
        return fail("a value was expected");
    }
};

}  // namespace

bool json_parse(std::string_view text, JsonValue& out, std::string& error) {
    Parser p;
    p.text = text;
    JsonValue parsed;
    if (!p.value(parsed, 0)) {
        error = p.error;
        return false;
    }
    p.skip();
    if (p.at != text.size()) {
        p.fail("text after the value");
        error = p.error;
        return false;
    }
    out = std::move(parsed);
    error.clear();
    return true;
}

}  // namespace ttyd
