# thug2-nx

<p align="center">
  <img src="hero.png" />
</p>

**Tony Hawk's Underground 2** (original Xbox, 2004) on the **Nintendo Switch**, statically recompiled from the Xbox
executable into a native ARM64 homebrew program (`.nro`). No emulator: the game's x86 code was translated to C++ ahead
of time, and a runtime stands in for the Xbox kernel, Direct3D 8 (drawn with **deko3d**, the Switch's own low level
graphics API), DirectSound and the controllers.

> [!IMPORTANT]
> This repository contains **no game files and no code generated from them**. You need your own legally obtained
> copy of *Tony Hawk's Underground 2* for the original Xbox (title ID `4156003C`, XDK 5849): its `default.xbe` and
> data folders, or a disc image. The recompiled code is generated on your own PC from your own XBE.

## Status

| Area | State |
|---|---|
| Boot, intro movies (Bink), menus | ✅ |
| Story mode, level loading, level changes | ✅ (Training, Boston tested) |
| Music and sound (DirectSound, ADPCM streams) | ✅ |
| Saving | ✅ (saved games in `hdd/E/UDATA/4156003c`) |
| Characters (skinning), lighting | ✅ |
| Performance (V1 handheld) | 56–60 fps most of the time in Eden, short dips into the low 50s in the heaviest Boston scenes. See [GRAPHICSMODS.md](GRAPHICSMODS.md) |
| Online / System Link | ❌ (network is stubbed: link down) |
| Tested on | Eden emulator (handheld, accurate CPU). Not yet measured on real hardware |

## How it works

```
 default.xbe (x86, your copy)
      │  xbe_symbols  ── finds the XDK library functions the runtime replaces (signatures for XDK 5849)
      │  xbe_recomp   ── decodes every function (Zydis) and writes it as C++ (64 files, ~100 MB)
      ▼
 game/generated/game/*.cpp ──┐
 sdk/runtime  (Xbox kernel, D3D8, DirectSound, XAPI, render thread)
 switch/      (libnx host: deko3d renderer, audio renderer, HID input, threads, clocks)
      │  devkitA64 GCC, -O2, statically linked
      ▼
 thug2.nro  (ARM64, runs on Horizon via the homebrew loader)
```

**Recompiled game code.** Every x86 instruction becomes C++ that operates on an `X86Context` (registers, flags, x87
stack) and on a 4 GB guest address space. The address space is reserved with `virtmemFindAslr` and backed lazily in
1 MB blocks through code memory (`svcCreateCodeMemory` / `svcControlCodeMemory`). Every recompiled function is
replaceable: hooks and HLE functions override them by name.

**Xbox kernel.** Threads (pthreads), events, timers, DPCs and APCs, files (SD card, or a disc image), memory, crypto
and the EEPROM are implemented in `sdk/runtime/kernel`. Files opened for asynchronous I/O report `STATUS_PENDING` as
the console's do: THUG2's music streamer relies on it.

**Direct3D 8.** The XDK functions that matter (draws, state, shaders, surfaces, push buffers) are replaced at the API
level. Raw NV2A commands the game writes itself, for example the vertex shader constants of its skinning, are read
back from the push buffer. The title thread records every draw for a **render thread**, which translates it:
- **Shaders:** NV2A vertex programs and register combiners become HLSL. HLSL is compiled with glslang to SPIR-V,
  SPIRV-Cross turns that into GLSL, and **uam** (deko3d's shader compiler, built into the program) produces DKSH.
  Compiled shaders are cached on the SD card (`shadercache/`).
- **Resources:** textures are swizzled and uploaded, render targets and depth buffers become deko3d images.
- **Drawing:** command lists are recorded into deko3d command buffers, three frames in flight, and presented
  through a deko3d swapchain.

**DirectSound** is mixed in software (Xbox ADPCM, streams, mix bins) and played through libnx's audio renderer.
Bink videos and the WMA decoder run as recompiled game code.

## Performance on the Tegra X1 (Switch V1)

Details, measurements and switches in **[GRAPHICSMODS.md](GRAPHICSMODS.md)**. In short:
- **Threads on all three application cores.** libnx would put every thread on core 0. Game threads prefer core 0,
  the render thread has core 1 to itself, audio and shader compilation run on core 2.
- **CPU at its official 1785 MHz boost clock** while the game runs (restored on exit).
- **Geometry cache:** unchanged vertex and index data is drawn from a GPU copy (verified byte for byte) instead of
  being uploaded every frame.
- **Vertex constants are updated in place** by command (`dkCmdBufPushConstants`), only the registers that changed.
- **Less work per draw:** smaller constant blocks for shader draws, fixed sampler hashing, a larger descriptor pool.
- **No per-access cost for the Xbox's write combined memory view:** only the one place that makes such pointers is
  patched.
- **Recompiled code at `-O2`, without FMA contraction** (`-ffp-contract=off`), so floating point results match the
  console's.

## Building

Everything runs on Windows.

### 1. Tools
- **Visual Studio 2022 Build Tools** with "Desktop development with C++" and "C++ Clang tools for Windows" (Clang,
  CMake, Ninja, Windows SDK). They build the recompiler.
- **devkitPro** with `switch-dev`, `deko3d`, `uam`, `switch-zlib`, `switch-libzstd`, `switch-libexpat`, and in its
  MSYS2: `cmake ninja bison flex` (MSYS2's own `cmake` and `ninja`, not the ucrt64 ones).
- **Python 3** with `mako` (`python -m pip install --user mako`).
- `third_party/`: `zydis` (v4.1.1, with submodules) and `sdl3` (3.4.16) are git submodules. Clone with
  `git clone --recursive`, or run `git submodule update --init --recursive` afterwards.
  `uam/generated/` is produced by `third_party/uam/tools/generate.sh` (bison, flex and the mako script). Without it,
  CMake reports "Cannot find source file …/generated/…".

> [!NOTE]
> The devkitPro MSYS2 puts a `cmd` script on the PATH. Call Windows' own `cmd.exe` as `$env:ComSpec` from PowerShell.

### 2. The game
Put your `default.xbe` with its `data` folder into `game/assets/` (a junction to your dump works). Never commit them.

### 3. Recompiler tools and the recompile
```powershell
& $env:ComSpec /c tools\build_tools.cmd
```
```powershell
cd game; ..\build-tools\xbe_recomp.exe config\game.toml --xdk ..\sdk\xdk
```
`config/game.toml` is part of this repository and holds hand-made entries marked `# by hand`: symbols the signatures
miss, extra function entries and the write combined `[[hook]]`. **Do not regenerate it with `xbe_symbols`**, which
would drop them. For a fresh config:
`xbe_symbols assets\default.xbe ..\sdk\xdk --out <other file>`, then merge the result by hand.

### 4. The NRO
In the devkitPro MSYS2 shell:
```bash
JOBS=12 ./switch/build.sh            # build-switch/thug2.nro
TARGET=thug2_host_check ./switch/build.sh   # only the runtime and host, without the recompiled code
VERBOSE=ON ./switch/build.sh         # every log level
```
A full build takes about 5 minutes with 12 jobs. Lower `JOBS` if GCC runs out of memory.

### 5. Package
```powershell
powershell -ExecutionPolicy Bypass -File tools\package_switch.ps1   # switch_sd\switch\thug2\
```

## Installing

### Switch (Atmosphère)
```
sdmc:/switch/thug2/thug2.nro
sdmc:/switch/thug2/thug2-settings.toml
sdmc:/switch/thug2/game/            <- default.xbe + data\ from your disc, or the .iso
```
- Start it in **title mode**: hold **R** while starting any installed game, then pick THUG2 in the homebrew menu.
  Applet mode (album) does not have enough memory.
- For a forwarder, pick the **39-bit** address space: the game reserves 4 GB of addresses for the Xbox's memory.
- Logs: `sdmc:/switch/thug2/logs/thug2.log`. Saves: `sdmc:/switch/thug2/hdd/`.

### Eden (emulator)
Copy the same folder into Eden's SD card (`%APPDATA%\eden\sdmc\switch\thug2\`) and open `thug2.nro` with Eden
(drag and drop, or `eden.exe <path to thug2.nro>`).

## Controls

A/B/X/Y are mapped **by position** by default, so the buttons lie under your thumb where they are on an Xbox
controller:

| Xbox controller | Switch (default, `buttons_by_name = false`) | Switch (`buttons_by_name = true`) |
|---|---|---|
| A (bottom) | **B** (bottom) | A |
| B (right) | **A** (right) | B |
| X (left) | **Y** (left) | X |
| Y (top) | **X** (top) | Y |
| Left trigger | L | L |
| Right trigger | R | R |
| White | ZL | ZL |
| Black | ZR | ZR |
| Start | + | + |
| Back | − | − |
| Left / right stick, clicks | Left / right stick, clicks | Left / right stick, clicks |
| D-pad | D-pad | D-pad |

Up to 4 controllers (handheld Joy-Cons, a pair or a Pro Controller as player 1). Rumble works.

**FPS counter:** hold **+** and **−** together for 3 seconds (player 1) to show or hide the frame rate and frame time
(ms) at the top right of the screen. It is off by default (`fps_counter = true` in the settings starts with it on). The
numbers are averaged over half a second. The game also sees + and − pressed, so it may pause.

## Settings
`thug2-settings.toml` next to the NRO. Every option is commented in the file. The most useful:

| Setting | Effect |
|---|---|
| `cpu_mhz = 1785` | Default. 0 keeps the system's clock (with sys-clk / Horizon OC) |
| `render_percent = 75` | Lower internal resolution if the GPU is the limit |
| `geometry_cache = false` | Upload all geometry every frame (for comparison) |
| `buttons_by_name = true` | Map A/B/X/Y by letter |
| `texture_check_frames = 1` | Check every texture every frame (if a texture updates late) |
| `fps_counter = true` | FPS and frame time counter at the top right from the start (+ and − held for 3 s toggle it) |

## Debugging
- `logs/thug2.log`:
  - every 10 s, `perf:` lines (fps, render thread phases, upload split, geometry cache)
  - CPU core placement (`cores: …`)
  - guest traps (`indirect call to … has no recompiled function`: add the address as `[[function]]` in
    `config/game.toml`)
- **Hang watchdog:** if no frame is presented for 8 s and again at 20 s, every guest thread's registers and the code
  addresses on its stack are logged.

## Repository layout

| Path | What |
|---|---|
| `switch/` | The Switch host: startup and settings (`main.cpp`), deko3d renderer (`deko.cpp`, `dk_core.*`, `dk_glsl.*`, `vk_shader.*`), audio, input, clocks, core placement, profiler, overlays |
| `sdk/` | The recompilation SDK: recompiler, XDK signatures (`xdk/5849`), runtime (kernel, D3D8, DirectSound, render thread) |
| `game/` | `config/game.toml` (recompiler input with the hand-made entries), `src/` (game info, hooks) |
| `tools/` | Build and package scripts |
| `third_party/` | Zydis, toml++, glslang, SPIRV-Cross, uam, Dear ImGui, SDL3, Vulkan headers |
| `GRAPHICSMODS.md` | All graphics and performance changes |

## Credits
- **[XboxXBE-Recomp](https://github.com/TGP482/XboxXBE-Recomp)** (recompiler and runtime): TGP482.
- **[mvp-nx](https://github.com/xsaja/mvp-nx)** (the Switch layer and deko3d renderer this port starts from): xsaja.
  It credits ChanseyIsTheBest, maddog847, gerisson1996 (BLACK-NX-PORT), RanggaCasper, StevensND, R-drg and others.
- **[deko3d](https://github.com/devkitPro/deko3d)** and **[uam](https://github.com/devkitPro/uam)**: fincs.
  **[libnx](https://github.com/switchbrew/libnx)** and **[devkitPro](https://devkitpro.org)**.
- glslang, SPIRV-Cross (Khronos Group), Zydis, toml++, Dear ImGui, SDL, zstd, expat, zlib.

## License
The code in this repository is released under the **GPL-3.0** ([LICENSE](LICENSE)), as mvp-nx, which it is based on.
Third-party parts keep their own licenses ([THIRD_PARTY.txt](THIRD_PARTY.txt)).

<sub>Tony Hawk's Underground 2 © 2004 Activision Publishing, Inc. This is an unofficial fan project, not affiliated
with Activision, Neversoft, Microsoft or Nintendo. The NRO contains code translated from the game's executable but no
game data. You need your own legally obtained copy.</sub>
