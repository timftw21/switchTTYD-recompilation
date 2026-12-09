#pragma once
// A small JSON reader for the files people edit by hand (the reference catalogue, input scripts): RFC 8259 text into a tree. Numbers are doubles; the order of an object's members is kept.

#include <string>
#include <string_view>
#include <vector>

namespace ttyd {

struct JsonMember;

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<JsonValue> array;
    std::vector<JsonMember> object;

    bool is_null() const { return kind == Kind::Null; }
    bool is_string() const { return kind == Kind::String; }
    bool is_number() const { return kind == Kind::Number; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }
    // The member of an object by name, or null.
    const JsonValue* find(std::string_view name) const;
    // The member as a string / number / bool when it has that kind, else the fallback.
    std::string string_or(std::string_view name, std::string fallback = {}) const;
    double number_or(std::string_view name, double fallback) const;
    bool bool_or(std::string_view name, bool fallback) const;
};

struct JsonMember {
    std::string name;
    JsonValue value;
};

// Parses one value surrounded by optional whitespace. On failure, retains out and reports the line and column.
bool json_parse(std::string_view text, JsonValue& out, std::string& error);

}  // namespace ttyd
