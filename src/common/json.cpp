#include "common/json.h"

#include <cmath>

namespace ttyd {

void JsonWriter::newline() {
    out_ += '\n';
    out_.append(stack_.size() * 2, ' ');
}

void JsonWriter::before_value() {
    if (after_key_) {
        after_key_ = false;
        return;
    }
    if (stack_.empty()) return;
    if (stack_.back().kind != '[') fail("JSON writer: value without a key inside an object");
    if (stack_.back().has_items) out_ += ',';
    stack_.back().has_items = true;
    newline();
}

JsonWriter& JsonWriter::key(std::string_view name) {
    if (stack_.empty() || stack_.back().kind != '{' || after_key_) fail("JSON writer: key outside an object");
    if (stack_.back().has_items) out_ += ',';
    stack_.back().has_items = true;
    newline();
    write_string(name);
    out_ += ": ";
    after_key_ = true;
    return *this;
}

JsonWriter& JsonWriter::begin_object() {
    before_value();
    out_ += '{';
    stack_.push_back({'{', false});
    return *this;
}

JsonWriter& JsonWriter::begin_array() {
    before_value();
    out_ += '[';
    stack_.push_back({'[', false});
    return *this;
}

JsonWriter& JsonWriter::end_object() {
    if (stack_.empty() || stack_.back().kind != '{') fail("JSON writer: unbalanced object");
    const bool items = stack_.back().has_items;
    stack_.pop_back();
    if (items) newline();
    out_ += '}';
    if (stack_.empty()) out_ += '\n';
    return *this;
}

JsonWriter& JsonWriter::end_array() {
    if (stack_.empty() || stack_.back().kind != '[') fail("JSON writer: unbalanced array");
    const bool items = stack_.back().has_items;
    stack_.pop_back();
    if (items) newline();
    out_ += ']';
    if (stack_.empty()) out_ += '\n';
    return *this;
}

JsonWriter& JsonWriter::value(std::string_view text) {
    before_value();
    write_string(text);
    return *this;
}

void JsonWriter::write_string(std::string_view text) {
    out_ += '"';
    for (const char c : text) {
        switch (c) {
            case '"': out_ += "\\\""; break;
            case '\\': out_ += "\\\\"; break;
            case '\n': out_ += "\\n"; break;
            case '\r': out_ += "\\r"; break;
            case '\t': out_ += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) out_ += std::format("\\u{:04x}", static_cast<unsigned>(c));
                else out_ += c;
        }
    }
    out_ += '"';
}

JsonWriter& JsonWriter::raw(std::string_view token) {
    before_value();
    out_ += token;
    return *this;
}

JsonWriter& JsonWriter::value(bool flag) { return raw(flag ? "true" : "false"); }

JsonWriter& JsonWriter::value(double number) {
    if (!std::isfinite(number)) return null();
    return raw(std::format("{}", number));
}

JsonWriter& JsonWriter::null() { return raw("null"); }

}  // namespace ttyd
