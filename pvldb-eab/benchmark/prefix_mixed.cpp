// Separate build for the fixed settings on held-out shoe products.
#include "prefix_topology.cpp"

// The arm for the first key is identical for all paths at a given wide rank.
// Only routing is outside the individual search clock.
API int prefix_mixed(const View* rows, const Store* alternate, int n, int k,
                     const int32_t* schedule, float* values, faiss::idx_t* ids,
                     int64_t* elapsed) {
    try {
        if (!rows || !alternate || !alternate->graph || !schedule || n < 50 ||
            k <= 0 || !values || !ids || !elapsed) return 1;
        for (int i = 0; i < 2; ++i) {
            auto& x = rows[i];
            if (!x.store || !x.store->graph || !x.queries || x.effort <= 0 ||
                alternate->owner->ntotal != x.store->owner->ntotal ||
                x.width <= 0 || x.width > x.store->owner->d ||
                ((x.width < x.store->owner->d) != (x.inverse != nullptr))) return 2;
        }
        View edges[2] = {rows[0],rows[1]};
        edges[1].store = alternate;
        for (int i = -50; i < n; ++i) {
            const int t = i < 0 ? i + 50 : i;
            const int row = schedule[2*t], key = schedule[2*t+1];
            if (row < 0 || row >= n || key < 0 || key > 1) return 3;
            auto* val = values + size_t(t)*k;
            auto* dst = ids + size_t(t)*k;
            const auto& data = rows[key];
            const auto& links = edges[key];
            if (i < 0) {
                traverse<false>(data, links, row, k, val, dst);
            } else {
                const auto start = Clock::now();
                traverse<false>(data, links, row, k, val, dst);
                elapsed[t] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start).count();
            }
        }
        return 0;
    } catch (...) { return 4; }
}
