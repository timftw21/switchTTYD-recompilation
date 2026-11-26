#pragma once
// Content meta (cnmt), tickets, control data (NACP) and program metadata (NPDM).

#include "common/json.h"

namespace ttyd {

struct ContentRecord {
    std::array<u8, 32> sha256;
    std::array<u8, 16> id;
    u64 size;
    u8 type;  // 0 Meta, 1 Program, 2 Data, 3 Control, 4 HtmlDocument, 5 LegalInformation
};

struct ContentMeta {
    u64 title_id = 0;
    u32 version = 0;
    u8 type = 0;  // 0x80 Application, 0x81 Patch
    u32 required_download_system_version = 0;
    u64 related_title_id = 0;  // patch ID (application) or application ID (patch)
    u32 required_system_version = 0;
    std::vector<ContentRecord> contents;
};

ContentMeta parse_cnmt(std::span<const u8> bytes);
const char* meta_type_name(u8 type);
const char* record_type_name(u8 type);
std::string system_version_text(u32 version);  // "18.1.0"

struct Ticket {
    std::string rights_id;  // hex
    std::array<u8, 16> title_key_block;
    u8 title_key_type;  // 0 common, 1 personalized
    u8 key_revision;
    std::string issuer;
};
Ticket parse_ticket(std::span<const u8> bytes);

void write_nacp_json(JsonWriter& json, std::span<const u8> nacp);
void write_npdm_json(JsonWriter& json, std::span<const u8> npdm);

}  // namespace ttyd
