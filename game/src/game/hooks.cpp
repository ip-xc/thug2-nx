// THUG2 hooks for default.xbe. A strong definition replaces the recompiled function at that address, for example:
//
// #include "xdk/hle.h"
//
// X86_EXTERN_FUNC(__imp__sub_00012345);
// X86_FUNC(sub_00012345) {
//     __imp__sub_00012345(ctx, base);  // the original
// }
//
// [[hook]] entries in config/game.toml call the functions below (void name(X86Context&, uint8_t*)).
#include <cstdint>

#include "cpu/x86_context.h"

// [[hook]] after 001E5718 (or ecx, 0xF0000000) in Lock2DSurface: the title asked for the write combined view of the
// surface (lock flag 0x40). On the Switch that view at 0xF0000000 is not mapped (Horizon maps physical memory once),
// so the pointer is folded onto the same memory at 0x80000000 before it is stored in the D3DLOCKED_RECT. This is the
// only place in the XBE that makes such a pointer (GRAPHICSMODS.md, "write combined pointers").
void Thug2FoldWriteCombined(X86Context& ctx, uint8_t*) {
#ifdef __SWITCH__
    if (ctx.ecx >= 0xF0000000u) ctx.ecx -= 0x70000000u;
#else
    (void)ctx;
#endif
}
