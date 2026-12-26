// Build separately. Use the same single-query kernel for all five diagnostic paths.
#include "prefix_search.cpp"

namespace {
template<bool Count>
int64_t traverse(const View& rows, const View& edges, int row,
                 int k, float* values, faiss::idx_t* ids) {
    Dist<Count> dis(rows, rows.queries + size_t(row) * rows.width);
    search_graph(dis, edges, k, values, ids);
    return dis.calls;
}
} // namespace

API int prefix_topology(const View* rows, const Store* edges, int n, int k, int timed,
                        float* values, faiss::idx_t* ids, int64_t* output) {
    try {
        if (!edges || !edges->graph || !rows || !rows->store || !rows->store->graph ||
            rows->store->owner->ntotal != edges->owner->ntotal || !rows->queries ||
            rows->width <= 0 || rows->width > rows->store->owner->d ||
            ((rows->width < rows->store->owner->d) != (rows->inverse != nullptr)) ||
            rows->effort <= 0 || n < 50 || k <= 0) return 1;
        View links = *rows;
        links.store = edges;
        for (int i = timed ? -50 : 0; i < n; ++i) {
            const int row = i < 0 ? i + 50 : i;
            float* distances = values + size_t(row) * k;
            auto* labels = ids + size_t(row) * k;
            if (!timed) {
                output[i] = traverse<true>(*rows, links, row, k, distances, labels);
            } else if (i < 0) {
                traverse<false>(*rows, links, row, k, distances, labels);
            } else {
                const auto start = Clock::now();
                traverse<false>(*rows, links, row, k, distances, labels);
                output[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start).count();
            }
        }
        return 0;
    } catch (...) { return 2; }
}
