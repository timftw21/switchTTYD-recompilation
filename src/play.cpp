// ttyd: the game with its settings (DESIGN.txt sections 8 and 9). Step 5 builds the window, the input, the audio device and the settings UI on SDL3 and Dear ImGui; until then this
// is the target that carries them (so that the pinned libraries build and link), and it starts nothing: no window, no audio device.

#include <SDL3/SDL_version.h>
#include <imgui.h>

#include <print>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    const int sdl = SDL_GetVersion();
    std::println("ttyd: the player is not built yet (SDL {}.{}.{}, Dear ImGui {}); ttyd-tool run --headless runs the game without a window", SDL_VERSIONNUM_MAJOR(sdl), SDL_VERSIONNUM_MINOR(sdl),
                 SDL_VERSIONNUM_MICRO(sdl), IMGUI_VERSION);
    return 2;
}
