#include "app/app.h"

// what the runtime asks of the game; strings must be set, hooks may stay null
const app::GameInfo app::kGame = {
    .title = L"Tony Hawk's Underground 2",
    .short_title = L"THUG2",
    .name = L"THUG2",
    .log = "thug2",
    .settings = "thug2-settings.toml",
    .splash = L"splash",
    .missing = L"Put the game in the game folder: its disc image (.iso), or default.xbe with its folders beside it.",
    .images = {{"default.xbe", "THUG2"}},
    .options = {},
    .load = nullptr,
    .save = nullptr,
    .init = nullptr,
    .loaded = nullptr,
    .window = nullptr,
    .message = nullptr,
    .ui = nullptr,
    .pad = nullptr,
    .rumble = nullptr,
};
