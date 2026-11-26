#include "install/metadata.h"

namespace ttyd {

const char* meta_type_name(u8 type) {
    switch (type) {
        case 0x01: return "SystemProgram";
        case 0x02: return "SystemData";
        case 0x03: return "SystemUpdate";
        case 0x80: return "Application";
        case 0x81: return "Patch";
        case 0x82: return "AddOnContent";
        case 0x83: return "Delta";
        default: return "unknown";
    }
}

const char* record_type_name(u8 type) {
    switch (type) {
        case 0: return "Meta";
        case 1: return "Program";
        case 2: return "Data";
        case 3: return "Control";
        case 4: return "HtmlDocument";
        case 5: return "LegalInformation";
        case 6: return "DeltaFragment";
        default: return "unknown";
    }
}

std::string system_version_text(u32 v) {
    return std::format("{}.{}.{}", v >> 26, (v >> 20) & 0x3F, (v >> 16) & 0xF);
}

ContentMeta parse_cnmt(std::span<const u8> b) {
    ContentMeta m;
    m.title_id = load<u64>(b, 0);
    m.version = load<u32>(b, 8);
    m.type = load<u8>(b, 0xC);
    const u16 extended_size = load<u16>(b, 0xE);
    const u16 content_count = load<u16>(b, 0x10);
    m.required_download_system_version = load<u32>(b, 0x18);
    if ((m.type == 0x80 || m.type == 0x81) && extended_size >= 0x10) {
        m.related_title_id = load<u64>(b, 0x20);
        m.required_system_version = load<u32>(b, 0x28);
    }
    const u64 records = 0x20 + u64{extended_size};
    for (u16 i = 0; i < content_count; ++i) {
        const auto r = slice(b, records + u64{i} * 0x38, 0x38);
        ContentRecord c;
        std::copy_n(r.begin(), 32, c.sha256.begin());
        std::copy_n(r.begin() + 0x20, 16, c.id.begin());
        c.size = u64{load<u32>(r, 0x30)} | (u64{r[0x34]} << 32);
        c.type = r[0x36];
        m.contents.push_back(c);
    }
    return m;
}

Ticket parse_ticket(std::span<const u8> b) {
    const u32 signature_type = load<u32>(b, 0);
    u64 data = 0;
    switch (signature_type) {
        case 0x10000: case 0x10003: data = 4 + 0x200 + 0x3C; break;
        case 0x10001: case 0x10004: data = 4 + 0x100 + 0x3C; break;
        case 0x10002: case 0x10005: data = 4 + 0x3C + 0x40; break;
        default: fail("ticket has unknown signature type 0x{:x}", signature_type);
    }
    Ticket t;
    t.issuer = std::string(c_string(slice(b, data, 0x40)));
    const auto block = slice(b, data + 0x40, 16);
    std::copy(block.begin(), block.end(), t.title_key_block.begin());
    t.title_key_type = load<u8>(b, data + 0x141);
    t.key_revision = load<u8>(b, data + 0x145);
    t.rights_id = hex(slice(b, data + 0x160, 16));
    return t;
}

namespace {

constexpr const char* kLanguages[16] = {
    "AmericanEnglish", "BritishEnglish", "Japanese",       "French",            "German",           "LatinAmericanSpanish",
    "Spanish",         "Italian",        "Dutch",          "CanadianFrench",    "Portuguese",       "Russian",
    "Korean",          "TraditionalChinese", "SimplifiedChinese", "BrazilianPortuguese"};

std::string text_field(std::span<const u8> b, u64 offset, u64 size) { return std::string(c_string(slice(b, offset, size))); }

}  // namespace

void write_nacp_json(JsonWriter& j, std::span<const u8> b) {
    if (b.size() < 0x4000) fail("control.nacp is {} bytes, expected 0x4000", b.size());
    j.begin_object();
    j.key("titles").begin_array();
    for (int i = 0; i < 16; ++i) {
        const std::string name = text_field(b, i * 0x300, 0x200);
        if (name.empty()) continue;
        j.begin_object().field("language", kLanguages[i]).field("name", name);
        j.field("publisher", text_field(b, i * 0x300 + 0x200, 0x100)).end_object();
    }
    j.end_array();
    j.field("display_version", text_field(b, 0x3060, 0x10));
    const u32 languages = load<u32>(b, 0x302C);
    j.key("supported_languages").begin_array();
    for (int i = 0; i < 16; ++i)
        if (languages >> i & 1) j.value(kLanguages[i]);
    j.end_array();
    j.field("startup_user_account", load<u8>(b, 0x3025));
    j.field("attribute_flags", load<u32>(b, 0x3028));
    j.field("parental_control_flags", load<u32>(b, 0x3030));
    j.field("screenshot", load<u8>(b, 0x3034) == 0 ? "allowed" : "denied");
    j.field("video_capture", load<u8>(b, 0x3035));
    j.field("presence_group_id", std::format("{:016x}", load<u64>(b, 0x3038)));
    j.field("save_data_owner_id", std::format("{:016x}", load<u64>(b, 0x3078)));
    j.field("user_account_save_data_size", load<s64>(b, 0x3080));
    j.field("user_account_save_data_journal_size", load<s64>(b, 0x3088));
    j.field("device_save_data_size", load<s64>(b, 0x3090));
    j.field("device_save_data_journal_size", load<s64>(b, 0x3098));
    j.field("bcat_delivery_cache_storage_size", load<s64>(b, 0x30A0));
    j.field("logo_type", load<u8>(b, 0x30F0));
    j.field("logo_handling", load<u8>(b, 0x30F1));
    j.end_object();
}

namespace {

const char* svc_name(u32 id) {
    static constexpr const char* names[] = {
        nullptr, "SetHeapSize", "SetMemoryPermission", "SetMemoryAttribute", "MapMemory", "UnmapMemory",
        "QueryMemory", "ExitProcess", "CreateThread", "StartThread", "ExitThread", "SleepThread",
        "GetThreadPriority", "SetThreadPriority", "GetThreadCoreMask", "SetThreadCoreMask",
        "GetCurrentProcessorNumber", "SignalEvent", "ClearEvent", "MapSharedMemory", "UnmapSharedMemory",
        "CreateTransferMemory", "CloseHandle", "ResetSignal", "WaitSynchronization", "CancelSynchronization",
        "ArbitrateLock", "ArbitrateUnlock", "WaitProcessWideKeyAtomic", "SignalProcessWideKey", "GetSystemTick",
        "ConnectToNamedPort", "SendSyncRequestLight", "SendSyncRequest", "SendSyncRequestWithUserBuffer",
        "SendAsyncRequestWithUserBuffer", "GetProcessId", "GetThreadId", "Break", "OutputDebugString",
        "ReturnFromException", "GetInfo", "FlushEntireDataCache", "FlushDataCache", "MapPhysicalMemory",
        "UnmapPhysicalMemory", "GetDebugFutureThreadInfo", "GetLastThreadInfo", "GetResourceLimitLimitValue",
        "GetResourceLimitCurrentValue", "SetThreadActivity", "GetThreadContext3", "WaitForAddress",
        "SignalToAddress", "SynchronizePreemptionState", "GetResourceLimitPeakValue"};
    if (id < std::size(names)) return names[id];
    switch (id) {
        case 0x40: return "CreateSession";
        case 0x41: return "AcceptSession";
        case 0x43: return "ReplyAndReceive";
        case 0x44: return "ReplyAndReceiveWithUserBuffer";
        case 0x45: return "CreateEvent";
        case 0x4B: return "CreateCodeMemory";
        case 0x4C: return "ControlCodeMemory";
        case 0x50: return "CreateSharedMemory";
        case 0x51: return "MapTransferMemory";
        case 0x52: return "UnmapTransferMemory";
        case 0x5F: return "FlushProcessDataCache";
        default: return nullptr;
    }
}

void write_kernel_capabilities(JsonWriter& j, std::span<const u8> caps) {
    std::vector<u32> syscalls;
    j.begin_object();
    u32 memory_maps = 0;
    for (u64 i = 0; i + 4 <= caps.size(); i += 4) {
        const u32 d = load<u32>(caps, i);
        switch (std::countr_one(d)) {
            case 3:
                j.key("thread_info").begin_object();
                j.field("lowest_priority", (d >> 4) & 0x3F).field("highest_priority", (d >> 10) & 0x3F);
                j.field("min_core", (d >> 16) & 0xFF).field("max_core", (d >> 24) & 0xFF).end_object();
                break;
            case 4:
                for (u32 bit = 0; bit < 24; ++bit)
                    if ((d >> (5 + bit)) & 1) syscalls.push_back(((d >> 29) & 7) * 24 + bit);
                break;
            case 6: case 7: case 10: ++memory_maps; break;
            case 13: j.field("program_type", (d >> 14) & 7); break;
            case 14: j.field("kernel_version", std::format("{}.{}", (d >> 19) & 0x1FFF, (d >> 15) & 0xF)); break;
            case 15: j.field("handle_table_size", (d >> 16) & 0x3FF); break;
            case 16: j.field("debug_flags", (d >> 17) & 3); break;
            default: break;
        }
    }
    j.field("memory_map_descriptors", memory_maps);
    std::sort(syscalls.begin(), syscalls.end());
    j.key("allowed_svcs").begin_array();
    for (const u32 id : syscalls) {
        const char* name = svc_name(id);
        j.value(name ? std::format("0x{:02x} {}", id, name) : std::format("0x{:02x}", id));
    }
    j.end_array();
    j.end_object();
}

}  // namespace

void write_npdm_json(JsonWriter& j, std::span<const u8> b) {
    if (c_string(slice(b, 0, 4)) != "META") fail("main.npdm has no META header");
    j.begin_object();
    j.field("name", text_field(b, 0x20, 0x10));
    j.field("is_64_bit", (load<u8>(b, 0xC) & 1) != 0);
    j.field("address_space_type", (load<u8>(b, 0xC) >> 1) & 7);
    j.field("main_thread_priority", load<u8>(b, 0xE));
    j.field("main_thread_core", load<u8>(b, 0xF));
    j.field("system_resource_size", load<u32>(b, 0x14));
    j.field("version", load<u32>(b, 0x18));
    j.field("main_thread_stack_size", load<u32>(b, 0x1C));

    const u32 aci = load<u32>(b, 0x70), aci_size = load<u32>(b, 0x74);
    const auto a = slice(b, aci, aci_size);
    if (c_string(slice(a, 0, 4)) != "ACI0") fail("main.npdm has no ACI0 section");
    j.field("program_id", std::format("{:016x}", load<u64>(a, 0x10)));

    const auto fs = slice(a, load<u32>(a, 0x20), load<u32>(a, 0x24));
    j.field("fs_access_permissions", std::format("0x{:016x}", load<u64>(fs, 4)));

    const auto sac = slice(a, load<u32>(a, 0x28), load<u32>(a, 0x2C));
    j.key("services").begin_array();
    for (u64 i = 0; i < sac.size();) {
        const u8 control = sac[i];
        const u64 length = (control & 7) + 1;
        const std::string name(c_string(slice(sac, i + 1, length)));
        j.value((control & 0x80) ? name + " (host)" : name);
        i += 1 + length;
    }
    j.end_array();

    j.key("kernel");
    write_kernel_capabilities(j, slice(a, load<u32>(a, 0x30), load<u32>(a, 0x34)));
    j.end_object();
}

}  // namespace ttyd
