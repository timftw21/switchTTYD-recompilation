#pragma once
// Small pretty-printing JSON writer for structured results and knowledge files.
// Output is deterministic: callers control key order.

#include <concepts>

#include "common/bytes.h"

namespace ttyd {

class JsonWriter {
public:
    JsonWriter& begin_object();
    JsonWriter& end_object();
    JsonWriter& begin_array();
    JsonWriter& end_array();
    JsonWriter& key(std::string_view name);

    JsonWriter& value(std::string_view text);
    JsonWriter& value(const char* text) { return value(std::string_view(text)); }
    JsonWriter& value(const std::string& text) { return value(std::string_view(text)); }
    JsonWriter& value(bool flag);
    JsonWriter& value(double number);
    template <std::integral T>
        requires(!std::same_as<T, bool>)
    JsonWriter& value(T number) {
        return raw(std::to_string(number));
    }
    JsonWriter& null();
    // A value that is already JSON text (another writer's whole output), placed as it is.
    JsonWriter& json(std::string_view text) { return raw(text); }

    template <class T>
    JsonWriter& field(std::string_view name, const T& v) {
        key(name);
        return value(v);
    }

    const std::string& text() const { return out_; }

private:
    JsonWriter& raw(std::string_view token);
    void before_value();
    void write_string(std::string_view text);
    void newline();

    struct Level {
        char kind;
        bool has_items;
    };
    std::string out_;
    std::vector<Level> stack_;
    bool after_key_ = false;
};

}  // namespace ttyd
