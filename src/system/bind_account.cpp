// nn::account: the console's user accounts. One local user (platform_config.h), preselected at launch, because the game's control
// data asks for a user account (StartupUserAccount = 1: the console's launcher makes the player pick a user before the game starts).
//
// Initialize and TryOpenPreselectedUser are native: the SDK's versions read the preselected user from the launch parameters the
// applet manager hands over (account::detail::GetInitializationInfo, a Uid and a flag in an SDK global, sdk 0x19ba10) and
// open the user through the account service (sdk 0x194060). account::GetUserId is pure (it returns the first 16 bytes of the
// handle, sdk 0x1932e0) and stays translated, so the handle below must have the SDK's layout:
//   Uid         { u64 words[2] }  16 bytes, never both zero
//   UserHandle  { Uid id; u64 context }  24 bytes (sdk 0x194060 stores three words; the context points at the SDK's own table, which
//               nothing here reads)

#include <atomic>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {
std::atomic<bool> g_initialized{false};
std::atomic<u64> g_opened{0};
}  // namespace

void account_report(JsonWriter& json) {
    const PlatformConfig& config = platform_config();
    json.key("account").begin_object().field("initialized", g_initialized.load()).field("users_opened", g_opened.load());
    json.field("user_id", std::format("0x{:016x}{:016x}", config.user_id[0], config.user_id[1])).end_object();
}

}  // namespace ttyd

using namespace ttyd;

TTYD_NATIVE(_ZN2nn7account10InitializeEv) {
    (void)c;
    g_initialized.store(true);
}

// bool TryOpenPreselectedUser(UserHandle*): true when the launcher chose a user.
TTYD_NATIVE(_ZN2nn7account22TryOpenPreselectedUserEPNS0_10UserHandleE) {
    const PlatformConfig& config = platform_config();
    if (!g_initialized.load() || config.control.startup_user_account == 0) return set_result(c, 0);
    u64* handle = arg_ptr<u64>(c, 0);
    handle[0] = config.user_id[0];
    handle[1] = config.user_id[1];
    handle[2] = 1;
    ++g_opened;
    set_result(c, 1);
}
