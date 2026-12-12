// Run without a GPU. Covers the mapping and slot boundaries used by the Windows CUDA path.
#include "strata/prefill/loan_backup.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

int main() {
    using namespace strata::prefill::loan_backup;
    uint8_t mem[96] = {}, alias[96] = {};
    std::vector<Region> regions;
    assert(!append_tail(regions, mem, alias, sizeof mem, alias, 6, 6, 8));
    assert(!append_tail(regions, mem, alias, sizeof mem, alias + 49, 6, 1, 8));
    assert(!append_tail(regions, mem, alias, sizeof mem, alias, SIZE_MAX, 1, 8));
    assert(regions.empty());
    for (size_t begin : {0, 48})
        assert(append_tail(regions, mem, alias, sizeof mem, alias + begin, 6, 2, 8));
    assert(regions[0].host == mem + 16 && regions[0].bytes == 32);
    assert(regions[1].host == mem + 64 && regions[1].bytes == 32);

    std::vector<Copy> copies;
    std::vector<const uint8_t*> slots;
    const size_t offsets[] = {0, 4, 16, 32, 56, 64, 65};
    auto offset = [&](int32_t i) { return offsets[i]; };
    assert(plan(regions, 1, 5, offset, copies, slots));
    assert(copies.size() == 2 && copies[0].first == 1 && copies[0].bytes == 28);
    assert(copies[1].first == 3 && copies[1].bytes == 32);
    assert(!slots[0] && slots[1] == mem + 16 && slots[2] == mem + 28);
    assert(slots[3] == mem + 64 && slots[4] == mem + 88);
    assert(!plan(regions, 1, 6, offset, copies, slots));
    assert(slots.empty() && copies.empty());
    assert(!plan(regions, -1, 1, offset, copies, slots));
    assert(!plan(regions, 1, 1, offset, copies, slots));
    std::puts("loan backup boundaries passed");
}
