#pragma once

namespace ttyd {

class JsonWriter;
// Select the asset decoder and room-loading enhancements before the game starts.
void faster_loading_install(bool enabled);
void field_loading_report(JsonWriter& json);

}  // namespace ttyd
