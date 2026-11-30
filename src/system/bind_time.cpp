// nn::time: the wall clock and the time zone. The SDK keeps the clock in a shared-memory page the time service maps
// (nn::time::detail::SharedMemoryClient, sdk 0x3d20e4) and asks the service's time-zone object, through an sf proxy, for every
// calendar conversion (sdk 0x3d2400); both need the service, so Initialize, Finalize, StandardUserSystemClock::GetCurrentTime
// and ToCalendarTime are native. DateToDays and DaysToDate are pure arithmetic and stay translated.
//
// The clock is the host's, and the time zone is the host's too (std::chrono's), unless run --clock froze both at one instant
// (then the zone is the fixed offset that instant was given in). Layouts (evidence: main 0x871e90 and 0x9f96a4 read them, sdk 0x3d2400
// builds them):
//   PosixTime            { s64 seconds since 1970-01-01 UTC }
//   CalendarTime         { s16 year; s8 month 1..12; s8 day 1..31; s8 hour; s8 minute; s8 second; pad } 8 bytes
//   CalendarAdditionalInfo { s32 dayOfWeek (Sunday 0); s32 yearDay (0-based); TimeZone } 24 bytes
//   TimeZone             { char standardTimeName[8]; bool isDaylightSavingTime; s32 utcOffset (seconds) } 16 bytes
// A call before nn::time::Initialize returns nn::time's ResultNotInitialized (module 116, description 0), as the SDK does.

#include <atomic>
#include <chrono>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

constexpr u32 kResultNotInitialized = 116;

std::atomic<s32> g_users{0};
std::atomic<u64> g_conversions{0};

struct ZoneInfo {
    s32 offset = 0;
    bool dst = false;
    char name[8] = {'U', 'T', 'C', 0, 0, 0, 0, 0};
};

ZoneInfo zone_at(s64 posix) {
    const PlatformConfig& config = platform_config();
    ZoneInfo zone;
    if (config.clock_fixed) {
        zone.offset = config.clock_utc_offset_seconds;
        if (zone.offset) std::snprintf(zone.name, sizeof zone.name, "%c%02d:%02d", zone.offset < 0 ? '-' : '+', std::abs(zone.offset) / 3600, std::abs(zone.offset) / 60 % 60);
        return zone;
    }
    try {
        const std::chrono::time_zone* host = std::chrono::current_zone();
        const std::chrono::sys_info info = host->get_info(std::chrono::sys_seconds{std::chrono::seconds{posix}});
        zone.offset = static_cast<s32>(info.offset.count());
        zone.dst = info.save.count() != 0;
        std::memset(zone.name, 0, sizeof zone.name);
        std::memcpy(zone.name, info.abbrev.data(), std::min<size_t>(info.abbrev.size(), 7));
    } catch (...) {
        // No time zone database on this machine: UTC.
    }
    return zone;
}

s64 now_posix() {
    const PlatformConfig& config = platform_config();
    if (config.clock_fixed) return config.clock_posix_seconds;
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// Days since 1970-01-01 to a civil date (proleptic Gregorian), after Howard Hinnant's algorithm.
void civil_from_days(s64 days, s32& year, s32& month, s32& day) {
    days += 719468;
    const s64 era = (days >= 0 ? days : days - 146096) / 146097;
    const s64 doe = days - era * 146097;
    const s64 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const s64 doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const s64 mp = (5 * doy + 2) / 153;
    day = static_cast<s32>(doy - (153 * mp + 2) / 5 + 1);
    month = static_cast<s32>(mp < 10 ? mp + 3 : mp - 9);
    year = static_cast<s32>(yoe + era * 400 + (month <= 2));
}

}  // namespace

// Loads the host time zone data before the guest starts, so no game thread waits for it (run --headless calls this once).
void time_start() { (void)zone_at(now_posix()); }

void time_report(JsonWriter& json) {
    const PlatformConfig& config = platform_config();
    json.key("time").begin_object().field("initialized_users", g_users.load()).field("conversions", g_conversions.load());
    json.field("clock", config.clock_fixed ? "fixed" : "host").field("time_zone", config.clock_fixed ? "fixed offset" : "host");
    if (config.clock_fixed) json.field("fixed_posix_seconds", config.clock_posix_seconds).field("fixed_utc_offset_seconds", config.clock_utc_offset_seconds);
    json.end_object();
}

}  // namespace ttyd

using namespace ttyd;

TTYD_NATIVE(_ZN2nn4time10InitializeEv) {
    ++g_users;
    set_result(c, 0);
}

TTYD_NATIVE(_ZN2nn4time8FinalizeEv) {
    s32 users = g_users.load();
    while (users > 0 && !g_users.compare_exchange_weak(users, users - 1)) {}
    set_result(c, 0);
}

TTYD_NATIVE(_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE) {
    if (g_users.load() == 0) return set_result(c, kResultNotInitialized);
    *arg_ptr<s64>(c, 0) = now_posix();
    set_result(c, 0);
}

TTYD_NATIVE(_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE) {
    if (g_users.load() == 0) return set_result(c, kResultNotInitialized);
    u8* calendar = arg_ptr<u8>(c, 0);
    u8* additional = arg_ptr<u8>(c, 1);
    const s64 posix = *arg_ptr<const s64>(c, 2);
    const ZoneInfo zone = zone_at(posix);
    const s64 local = posix + zone.offset;
    s64 days = local / 86400, seconds = local % 86400;
    if (seconds < 0) {
        seconds += 86400;
        --days;
    }
    s32 year, month, day;
    civil_from_days(days, year, month, day);
    ++g_conversions;
    if (calendar) {
        const s16 year16 = static_cast<s16>(year);
        std::memcpy(calendar, &year16, 2);
        calendar[2] = static_cast<u8>(month);
        calendar[3] = static_cast<u8>(day);
        calendar[4] = static_cast<u8>(seconds / 3600);
        calendar[5] = static_cast<u8>(seconds / 60 % 60);
        calendar[6] = static_cast<u8>(seconds % 60);
        calendar[7] = 0;
    }
    if (additional) {
        // Days since January 1 of the same year: the days of the months before this one, plus the day of the month.
        static constexpr s32 kCumulative[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
        const bool leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
        const s32 year_day = kCumulative[month - 1] + day - 1 + (leap && month > 2 ? 1 : 0);
        const s32 day_of_week = static_cast<s32>(((days % 7) + 11) % 7);  // 1970-01-01 was a Thursday (4)
        std::memset(additional, 0, 24);
        std::memcpy(additional + 0, &day_of_week, 4);
        std::memcpy(additional + 4, &year_day, 4);
        std::memcpy(additional + 8, zone.name, 8);
        additional[16] = zone.dst ? 1 : 0;
        std::memcpy(additional + 20, &zone.offset, 4);
    }
    set_result(c, 0);
}
