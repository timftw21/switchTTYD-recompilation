#pragma once
// A native hook on one indirect call site of the guest (dispatch_call, cpu/dispatch.cpp): the call made at `site` goes to `hook` instead, with the target and the host function it
// resolved to, so native code can run it, skip it or run it again. One site at a time, set before guest code runs. For enhancements and their experiments; never in accuracy runs.
//
// Not included by cpu/guest.h (the precompiled header of every shard): changing this file does not rebuild the guest code.

#include "cpu/context.h"

namespace ttyd {

using DispatchSiteHook = void (*)(Context& c, u64 target, GuestFn fn);
void dispatch_set_site_hook(u64 site, DispatchSiteHook hook);
u64 guest_module_base(const char* name);  // the guest address of a module's start (main, sdk), 0 when there is none

}  // namespace ttyd
