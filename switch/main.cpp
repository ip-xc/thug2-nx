// The Switch host: the applet's loop, the settings and folders under sdmc:/switch/thug2, the screen size; the game is
// described by app::kGame (game/src/common/game_info.cpp). BLACK-NX-PORT's switch/main.cpp with MVP's settings
// (xbox_720p) and title mode check. Adapted for THUG2 (title 4156003C).
#include <switch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>

#include <imgui.h>
#include <toml++/toml.hpp>

#include "app/app.h"
#include "build_info.h"
#include "build_stamp.h"
#include "core/input.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "host.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace {

constexpr const char* kDir = "sdmc:/switch/thug2";

std::atomic<uint32_t> g_surface_epoch{0};
AppletOperationMode g_op_mode = AppletOperationMode_Handheld;  // the console's real mode
std::atomic<bool> g_docked{false};  // the mode the output follows: the real one, or ReverseNX-RT's when picked
bool g_saltynx = true;              // the saltynx setting

app::Mode ScreenMode() {
    return g_docked ? app::Mode{1920, 1080} : app::Mode{1280, 720};
}

}  // namespace

namespace host {

void* Window() { return nwindowGetDefault(); }
bool Foreground() { return true; }
uint32_t SurfaceEpoch() { return g_surface_epoch; }

void WindowPixels(int& w, int& h) {
    app::Mode m = ScreenMode();
    w = int(m.width);
    h = int(m.height);
}

}  // namespace host

namespace {
// buttons_by_name in the settings file: false (default) maps the face buttons by position, true by their letter
bool g_buttons_by_name = false;
// renderer in the settings file: "deko3d" (the console's own API, the default) or "vulkan" (NVK)
std::string g_renderer = "deko3d";
// deko3d_cached_upload: the upload ring CPU cached and cleaned before each submit, instead of uncached
bool g_dk_cached_upload = true;
// texture_check_frames: a texture nobody locked is hashed whole once in this many frames, sampled in the others
uint32_t g_texture_check_frames = 8;
// THUG2 geometry_cache: vertex and index data that did not change drawn from a GPU copy (GRAPHICSMODS.md)
bool g_geometry_cache = true;
// profile: the sampling profiler (profiler.cpp) writes logs/prof.bin
bool g_profile = false;
// THUG2 fps_counter: the FPS and frame time counter at the top right is on at start
bool g_fps_counter = false;
}  // namespace

namespace host {
bool ButtonsByName() { return g_buttons_by_name; }
bool UseDeko3d() { return g_renderer == "deko3d"; }
bool DekoCachedUpload() { return g_dk_cached_upload; }
uint32_t TextureCheckFrames() { return g_texture_check_frames; }
bool GeometryCache() { return g_geometry_cache; }
bool FpsCounter() { return g_fps_counter; }
}  // namespace host

namespace app {

namespace {

std::filesystem::path File() { return ExeDir() / kGame.settings; }

toml::table Table() {
    const Settings& s = Get();
    // display_mode, width and height mean nothing on the Switch: the screen's size is the output
    toml::table t{{"render_percent", int64_t(s.render_percent)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"vsync", s.vsync},
                  {"xbox_720p", s.xbox_720p},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"buttons_by_name", g_buttons_by_name},
                  {"renderer", g_renderer},
                  {"deko3d_cached_upload", g_dk_cached_upload},
                  {"texture_check_frames", int64_t(g_texture_check_frames)},
                  {"geometry_cache", g_geometry_cache},
                  {"state_tracking", gpu::g_track_state},
                  {"render_spin_us", int64_t(gpu::g_render_spin_us.load())},
                  {"draw_copy", gpu::g_draw_copy.load()},
                  {"saltynx", g_saltynx},
                  {"profile", g_profile},
                  {"fps_counter", g_fps_counter},
                  {"reuse_constants", gpu::g_reuse_constants.load()},
                  {"cpu_mhz", int64_t(host::ClockWanted("cpu"))},
                  {"gpu_mhz", int64_t(host::ClockWanted("gpu"))},
                  {"mem_mhz", int64_t(host::ClockWanted("mem"))}};
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

// the Switch starts at the console's own pace: 30 frames a second, vsync on, the frame at the screen's height
Settings DefaultSettings() {
    Settings s;
    s.render_percent = 100;
    s.fps_cap = 60;
    s.vsync = true;
    s.xbox_720p = true;  // the game believes the TV is a 720p HDTV
    gpu::g_draw_copy = true;  // the vertices copied as each draw is made: no per-draw wait (validated on the PC)
    gpu::g_track_state = true;  // the render thread compares only the render states and constants written
    gpu::g_reuse_constants = true;  // a draw with the previous draw's constants reuses their upload
    // THUG2 (GRAPHICSMODS.md): the CPU at its official boost clock while the game runs (handheld too); cpu_mhz = 0 in the
    // settings keeps the system's (for sys-clk or Horizon OC users). Eden ignores it.
    host::SetClockWanted("cpu", 1785);
    return s;
}

Settings& Get() {
    static Settings s = DefaultSettings();
    return s;
}

void Load() {
    Settings& s = Get();
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    s.render_percent = t["render_percent"].value_or(s.render_percent);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.vsync = t["vsync"].value_or(s.vsync);
    s.xbox_720p = t["xbox_720p"].value_or(s.xbox_720p);
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    g_buttons_by_name = t["buttons_by_name"].value_or(g_buttons_by_name);
    g_renderer = t["renderer"].value_or(g_renderer);
    if (g_renderer != "vulkan") g_renderer = "deko3d";
    g_dk_cached_upload = t["deko3d_cached_upload"].value_or(g_dk_cached_upload);
    gpu::g_track_state = t["state_tracking"].value_or(gpu::g_track_state);
    g_texture_check_frames = std::clamp<uint32_t>(t["texture_check_frames"].value_or(g_texture_check_frames), 1, 60);
    g_geometry_cache = t["geometry_cache"].value_or(g_geometry_cache);
    gpu::g_render_spin_us = std::min<uint32_t>(t["render_spin_us"].value_or(gpu::g_render_spin_us.load()), 2000);
    gpu::g_draw_copy = t["draw_copy"].value_or(gpu::g_draw_copy.load());
    g_saltynx = t["saltynx"].value_or(g_saltynx);
    g_profile = t["profile"].value_or(g_profile);
    g_fps_counter = t["fps_counter"].value_or(g_fps_counter);
    gpu::g_reuse_constants = t["reuse_constants"].value_or(gpu::g_reuse_constants.load());
    for (const char* c : {"cpu", "gpu", "mem"})
        host::SetClockWanted(c, t[std::string(c) + "_mhz"].value_or(host::ClockWanted(c)));
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
}

void Save() {
    std::ofstream f(File());
    f << Table() << "\n";
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

void LogSystem() {
    std::time_t now = std::time(nullptr);
    char date[32] = {};
    std::strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    LOGR("%ls (%s), %s, build %s (%s), Switch", kGame.title, IMAGE_XBE, date, THUG2_NX_BUILD, THUG2_NX_STAMP);
    LOGR("Path: %s", ExeDir().c_str());
    u64 total = 0, used = 0;
    svcGetInfo(&total, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);
    LOGR("Applet: %s, memory %llu MB (%llu MB used)",
         appletGetAppletType() == AppletType_Application ? "application (full memory)" : "applet",
         (unsigned long long)(total >> 20), (unsigned long long)(used >> 20));
    Mode desk = Desktop();
    LOGR("Display: %ux%u (%s)", desk.width, desk.height, g_docked ? "docked" : "handheld");
    LogSettings();
}

void ApplyDisplay() {}

Mode Desktop() { return ScreenMode(); }

Mode Output() { return Desktop(); }

bool Widescreen() {
    Mode m = Output();
    return m.width * 2 >= m.height * 3;  // 3:2 or wider
}

float RenderScale(uint32_t guest_height) {
    float h = Output().height * (Get().render_percent / 100.0f);
    return guest_height ? std::max(h / guest_height, 0.1f) : 1.0f;
}

std::filesystem::path ExeDir() { return std::filesystem::path(kDir); }

int Instance() { return 0; }

void* Window() { return nwindowGetDefault(); }

// no splash and no relaunch into another executable on the Switch
bool OpenSplash() { return false; }
void SplashFirstFrame() {}
void CloseSplash() {}
void OpenGameWindow(bool) {}
bool StartHandover() { return false; }
bool HandingOver() { return false; }
void FinishHandover() {}

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

// THUG2: frames presented (D3DDevice_Swap calls Pace once a frame), for the hang watchdog in main()
std::atomic<uint64_t> g_frames{0};

void Pace() {
    g_frames++;
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    uint32_t cap = Get().fps_cap;
    auto now = clock::now();
    if (!cap) {
        next = now;
        return;
    }
    auto period = std::chrono::nanoseconds(1000000000ull / cap);
    next += period;
    if (next < now - period) next = now;
    while (clock::now() + std::chrono::milliseconds(2) < next) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    while (clock::now() < next) std::this_thread::yield();
    gpu::g_perf_idle_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - now).count());
}

}  // namespace app

namespace {

void InitUi() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    io.BackendPlatformName = "switch_libnx";
}

}  // namespace

// libnx calls this for any CPU exception: the report goes to the log, then the process ends, so the log's last lines
// say where. pc - main + main's ELF address (aarch64-none-elf-nm thug2.elf) is the ELF address.
int main(int, char**);

extern "C" {
alignas(16) u8 __nx_exception_stack[0x4000];
u64 __nx_exception_stack_size = sizeof(__nx_exception_stack);

void __libnx_exception_handler(ThreadExceptionDump* ctx) {
    uintptr_t base = reinterpret_cast<uintptr_t>(kernel::g_base);
    uint64_t far = ctx->far.x;
    LOGE("crash: exception %u at pc %016llX lr %016llX sp %016llX, address %016llX", ctx->error_desc,
         (unsigned long long)ctx->pc.x, (unsigned long long)ctx->lr.x, (unsigned long long)ctx->sp.x,
         (unsigned long long)far);
    LOGE("crash: main at %p; guest base %p%s", reinterpret_cast<void*>(&main), kernel::g_base,
         base && far >= base && far < base + (1ull << 32) ? "" : " (address outside guest memory)");
    if (base && far >= base && far < base + (1ull << 32)) LOGE("crash: guest address %08X", uint32_t(far - base));
    for (int i = 0; i < 29; i += 4)
        LOGE("crash: x%-2d %016llX %016llX %016llX %016llX", i, (unsigned long long)ctx->cpu_gprs[i].x,
             (unsigned long long)ctx->cpu_gprs[i + 1].x, (unsigned long long)ctx->cpu_gprs[i + 2].x,
             (unsigned long long)ctx->cpu_gprs[i + 3].x);
    // on a guest thread: its registers and the return addresses on its stack place the guest code
    if (kernel::Thread* t = kernel::Current(); t && t->ctx) {
        LOGE("crash: on guest thread %X", t->id);
        kernel::LogGuestStack(*t->ctx, 256);
    }
    logx::Flush();
    svcExitProcess();
}
}

// the driver (Mesa) ends the process with abort() or a failed assert, not a CPU exception: say where first
extern "C" [[noreturn]] void abort() {
    LOGE("crash: abort() called from %p (main at %p)", __builtin_return_address(0), reinterpret_cast<void*>(&main));
    logx::Flush();
    std::fflush(stderr);
    svcExitProcess();
    __builtin_unreachable();
}

extern "C" [[noreturn]] void __assert_func(const char* file, int line, const char* func, const char* expr) {
    LOGE("crash: assert %s failed in %s, %s:%d", expr, func ? func : "?", file, line);
    abort();
}

namespace {

// opened from the album (applet mode) the title gets a fraction of the memory: hbmenu must run over a game
bool TitleMode() {
    AppletType t = appletGetAppletType();
    return t == AppletType_Application || t == AppletType_SystemApplication;
}

// a message to the player before the game runs: the console's error applet, then the title ends
void Fatal(const char* text) {
    LOGE("%s", text);
    logx::Flush();
    ErrorApplicationConfig c;
    errorApplicationCreate(&c, text, nullptr);
    errorApplicationShow(&c);
}

}  // namespace

int main(int, char**) {
    // an uncaught C++ exception or std::abort ends the process without a CPU exception: say so in the log first
    std::set_terminate([] {
        try {
            if (auto e = std::current_exception()) std::rethrow_exception(e);
            LOGE("crash: std::terminate (abort, no exception)");
        } catch (const std::system_error& e) {
            LOGE("crash: uncaught std::system_error %d: %s", e.code().value(), e.what());
        } catch (const std::exception& e) {
            LOGE("crash: uncaught exception: %s", e.what());
        } catch (...) {
            LOGE("crash: uncaught exception of an unknown type");
        }
        logx::Flush();
        svcExitProcess();
    });
    appletLockExit();
    g_op_mode = appletGetOperationMode();
    g_docked = g_op_mode == AppletOperationMode_Console;
    std::filesystem::create_directories(std::filesystem::path(kDir) / "logs");
    // what the driver prints goes to stderr: a file beside the logs, written as it comes
    std::freopen((std::string(kDir) + "/logs/stderr.log").c_str(), "w", stderr);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    logx::Init((app::ExeDir() / "logs").string(), app::kGame.log);
    app::Load();
    if (app::kGame.init) app::kGame.init();
    host::OverlaysEnable(g_saltynx);
    host::OverlaysInit();  // before the game: its sm session can be lent for a moment if the process has no other
    g_docked = host::OverlaysDocked(g_op_mode == AppletOperationMode_Console);
    app::LogSystem();
    host::ApplyClocks();
    if (g_profile) host::StartProfiler();

    if (!TitleMode()) {
        Fatal("THUG2 needs title mode: hold R while starting any installed game to open hbmenu, then pick THUG2 "
              "(not from the album).");
        appletUnlockExit();
        return 1;
    }

    app::GameFiles game;
    if (!app::FindGame(game)) {
        Fatal("THUG2: game files not found (title ID 4156003C). Copy default.xbe with its folders, or the .iso, "
              "to sdmc:/switch/thug2/game.");
        appletUnlockExit();
        return 1;
    }

    LOGI("app: ImGui");
    InitUi();
    LOGI("app: controllers");
    input::Init();
    LOGI("app: game window hook");
    if (app::kGame.window) app::kGame.window(nwindowGetDefault());
    LOGI("app: booting the image");
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (app::ExeDir() / "hdd").string())) {
        Fatal("THUG2 could not boot. See the log in sdmc:/switch/thug2/logs.");
        appletUnlockExit();
        return 1;
    }

    // the applet's messages (HOME, docking, exit) on this thread; the game runs on its own
    auto alive = std::chrono::steady_clock::now();
    while (appletMainLoop()) {
        // a line every 5 seconds: a log that stops with these still coming is a hang, not an exit
        if (std::chrono::steady_clock::now() - alive > std::chrono::seconds(5)) {
            alive = std::chrono::steady_clock::now();
            LOGI("app: alive");
        }
        AppletOperationMode m = appletGetOperationMode();
        if (m != g_op_mode) {
            g_op_mode = m;
            LOGR("app: console %s", m == AppletOperationMode_Console ? "docked" : "handheld");
            host::ApplyClocks();  // the system set its own for the new mode
        }
        host::WatchClocks();
        // THUG2 watchdog: no frame for 8 s (and again at 20 s) after the game has drawn, log every guest thread's
        // registers and the code addresses on its stack, to place a hang without a debugger
        {
            static uint64_t last_frames = 0;
            static auto last_change = std::chrono::steady_clock::now();
            static int dumps = 0;
            uint64_t f = app::g_frames.load();
            auto now = std::chrono::steady_clock::now();
            if (f != last_frames) {
                last_frames = f;
                last_change = now;
                dumps = 0;
            } else if (f && dumps < 2 && now - last_change > std::chrono::seconds(dumps ? 20 : 8)) {
                dumps++;
                LOGR("watchdog: no frame for %d s (frame %llu), guest threads:", dumps == 1 ? 8 : 20,
                     (unsigned long long)f);
                // THUG2: the menu's wait loop (sub_0002D6BF) polls the music stream objects (sub_0005ECF0)
                {
                    LOGR("watchdog: state 39E1A0=%X music 276708=%02X streams 29FB6C=%08X 29FB70=%08X",
                         kernel::R32(0x39E1A0), kernel::G<uint8_t>(0x276708), kernel::R32(0x29FB6C), kernel::R32(0x29FB70));
                    for (uint32_t s : {kernel::R32(0x29FB6C), kernel::R32(0x29FB70)}) {
                        if (s < 0x10000 || !mem::IsCommitted(s)) continue;
                        for (uint32_t o = 0; o < 0xC0; o += 0x20)
                            LOGR("watchdog:   %08X+%02X: %08X %08X %08X %08X %08X %08X %08X %08X", s, o, kernel::R32(s + o),
                                 kernel::R32(s + o + 4), kernel::R32(s + o + 8), kernel::R32(s + o + 12), kernel::R32(s + o + 16),
                                 kernel::R32(s + o + 20), kernel::R32(s + o + 24), kernel::R32(s + o + 28));
                    }
                }
                for (auto& t : kernel::Threads()) {
                    if (!t || !t->ctx) continue;
                    LOGR("watchdog: thread %X (suspend %d)", t->id, t->suspend.load());
                    kernel::LogGuestStack(*t->ctx, 160);
                }
                logx::Flush();
            }
        }
        // the output follows ReverseNX-RT's pick when there is one (no event for it: asked every 100 ms)
        bool docked = host::OverlaysDocked(m == AppletOperationMode_Console);
        if (docked != g_docked) {
            g_docked = docked;
            g_surface_epoch++;
            LOGR("app: output %s%s", docked ? "docked" : "handheld",
                 docked != (m == AppletOperationMode_Console) ? " (ReverseNX-RT)" : "");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    host::RestoreClocks();
    logx::Flush();
    kernel::Shutdown(0);
    appletUnlockExit();
    return 0;
}
