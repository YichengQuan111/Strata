// A prompt can temporarily use the end of each streamed INT8 K/V array as
// pinned storage for the exact expert slots that its workspace overwrites.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill::loan_backup {

struct Region {
    uint8_t* host;
    size_t bytes;
};

// Translate the device alias to the host pointer. No region includes a
// partial page, a scale array, the drafter's ring, or a live K/V row.
inline bool append_tail(std::vector<Region>& regions, uint8_t* cpu, const void* alias, size_t allocation,
                        const void* codes, size_t pages, size_t keep_pages, size_t page_bytes) {
    const auto base = reinterpret_cast<uintptr_t>(alias);
    const auto addr = reinterpret_cast<uintptr_t>(codes);
    if (!cpu || !base || !addr || addr < base || !page_bytes || keep_pages >= pages) return false;
    const size_t off = addr - base;
    if (off > allocation || pages > (allocation - off) / page_bytes) return false;
    regions.push_back({cpu + off + keep_pages * page_bytes, (pages - keep_pages) * page_bytes});
    return true;
}

struct Copy {
    int32_t first;
    uint8_t* host;
    size_t bytes;
};

// Group consecutive slots in one transfer. Keep the cache's padding and never
// split a blob across two regions. Plan the entire loan before copying anything.
template<class Offset>
bool plan(const std::vector<Region>& regions, int32_t first, int32_t end, Offset offset,
          std::vector<Copy>& copies, std::vector<const uint8_t*>& slots) {
    copies.clear();
    slots.clear();
    if (first < 0 || first >= end) return false;
    slots.resize((size_t) end);
    int32_t i = first;
    for (const auto& r : regions) {
        const int32_t start = i;
        const auto base = offset(start);
        while (i < end && offset(i + 1) > offset(i) && offset(i + 1) - base <= r.bytes) {
            slots[(size_t) i] = r.host + (offset(i) - base);
            ++i;
        }
        if (i > start) copies.push_back({start, r.host, (size_t) (offset(i) - base)});
        if (i == end) return true;
    }
    copies.clear();
    slots.clear();
    return false;
}

}  // namespace strata::prefill::loan_backup
