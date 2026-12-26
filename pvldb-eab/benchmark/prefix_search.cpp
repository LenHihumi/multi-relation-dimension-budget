// One-query search for three layouts, linked to the same version of Faiss.
// Only indexes built in memory by the caller are passed to read_index.
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/VisitedTable.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using namespace faiss;
using Heap = HNSW::C_distance;
using Clock = std::chrono::steady_clock;

// One owned index, no copied rows or shortened links/lists.
struct Store {
    std::unique_ptr<Index> owner;
    IndexHNSWFlat* graph;
    IndexIVFFlat* ivf;
    const float* flat;

    Store(const uint8_t* bytes, size_t n, int64_t count, int d, bool hnsw) {
        VectorIOReader reader;
        reader.data.assign(bytes, bytes + n);
        owner.reset(read_index(&reader));
        if (!owner || owner->metric_type != METRIC_L2 || owner->d != d ||
            owner->ntotal != count || reader.rp != n)
            throw std::runtime_error("invalid index");
        graph = dynamic_cast<IndexHNSWFlat*>(owner.get());
        ivf = dynamic_cast<IndexIVFFlat*>(owner.get());
        if (hnsw ? !graph : (!ivf || !dynamic_cast<ArrayInvertedLists*>(ivf->invlists)))
            throw std::runtime_error("expected HNSWFlat or IVFFlat");
        auto* base = dynamic_cast<IndexFlat*>(graph ? graph->storage : ivf->quantizer);
        if (!base || base->d != d || base->ntotal != (graph ? count : idx_t(ivf->nlist)))
            throw std::runtime_error("invalid flat storage");
        flat = base->get_xb();
    }
};

struct View {
    const Store* store;
    const float* queries;
    const float* inverse; // null for native width, otherwise per insertion ID
    int width;
    int effort;
};

// On normalized rows, squared L2 and negative inner product have identical
// order in exact arithmetic. Only the first 'width' coordinates are scored.
template<bool Count>
struct Dist final : DistanceComputer {
    const float* q;
    const float* base;
    const float* inv;
    const size_t stride;
    const size_t width;
    int64_t calls = 0;

    Dist(const View& v, const float* query)
        : q(query), base(v.store->flat), inv(v.inverse),
          stride(v.store->owner->d), width(v.width) {}

    void set_query(const float* query) override { q = query; }
    float symmetric_dis(idx_t, idx_t) override {
        throw std::runtime_error("search does not build edges");
    }
    float scale(float dp, idx_t id) const {
        return inv ? -dp * inv[id] : -dp;
    }
    float one(const float* row, idx_t id) {
        if constexpr (Count) ++calls;
        return scale(fvec_inner_product(q, row, width), id);
    }
    float operator()(idx_t id) override { return one(base + id * stride, id); }

    void four(const float* a, const float* b, const float* c, const float* d,
              idx_t ia, idx_t ib, idx_t ic, idx_t id,
              float& x, float& y, float& z, float& w) {
        if constexpr (Count) calls += 4;
        fvec_inner_product_batch_4(q, a, b, c, d, width, x, y, z, w);
        x = scale(x, ia);
        y = scale(y, ib);
        z = scale(z, ic);
        w = scale(w, id);
    }
    void distances_batch_4(idx_t a, idx_t b, idx_t c, idx_t d,
                           float& x, float& y, float& z, float& w) override {
        four(base + a * stride, base + b * stride, base + c * stride, base + d * stride,
             a, b, c, d, x, y, z, w);
    }
};

template<bool Count>
void search_graph(Dist<Count>& dis, const View& v, int k, float* values, idx_t* ids) {
    auto* g = v.store->graph;
    auto& seen = VisitedTable::get_reusable(g->ntotal, g->hnsw.use_visited_hashset);
    using Block = HeapBlockResultHandler<Heap>;
    Block block(1, values, ids, k);
    Block::SingleResultHandler results(block);
    SearchParametersHNSW params;
    params.efSearch = v.effort;
    results.begin(0);
    g->hnsw.search(dis, g, results, seen, &params);
    results.end();
    seen.advance();
}

template<bool Count>
void search_lists(Dist<Count>& dis, const View& v, int k, float* values, idx_t* ids) {
    const auto* ix = v.store->ivf;
    const size_t probes = v.effort;
    std::vector<float> coarse(probes);
    std::vector<idx_t> selected(probes);
    heap_heapify<Heap>(probes, coarse.data(), selected.data());
    for (size_t i = 0; i < ix->nlist; ++i) {
        // A centroid is a mean. Truncate it without normalizing or refitting.
        const float d = fvec_L2sqr(dis.q, dis.base + i * dis.stride, dis.width);
        if (d < coarse[0])
            heap_replace_top<Heap>(probes, coarse.data(), selected.data(), d, i);
    }
    heap_reorder<Heap>(probes, coarse.data(), selected.data());
    heap_heapify<Heap>(k, values, ids);
    auto add = [&](float value, idx_t id) {
        if (value < values[0]) heap_replace_top<Heap>(k, values, ids, value, id);
    };
    const auto* lists = ix->invlists;
    for (const idx_t list : selected) {
        const size_t n = lists->list_size(list);
        if (!n) continue;
        // ArrayInvertedLists returns borrowed, contiguous storage.
        const auto* labels = lists->get_ids(list);
        const auto* rows = reinterpret_cast<const float*>(lists->get_codes(list));
        size_t i = 0;
        const auto s = dis.stride;
        for (; i + 4 <= n; i += 4) {
            const auto* p = rows + i * s;
            float a, b, c, d;
            dis.four(p, p + s, p + 2 * s, p + 3 * s,
                     labels[i], labels[i+1], labels[i+2], labels[i+3], a, b, c, d);
            add(a, labels[i]);
            add(b, labels[i+1]);
            add(c, labels[i+2]);
            add(d, labels[i+3]);
        }
        for (; i < n; ++i)
            add(dis.one(rows + i * s, labels[i]), labels[i]);
        lists->release_codes(list, reinterpret_cast<const uint8_t*>(rows));
        lists->release_ids(list, labels);
    }
    heap_reorder<Heap>(k, values, ids);
}

template<bool Count>
int64_t search(const View& v, int row, int k, float* values, idx_t* ids) {
    Dist<Count> dis(v, v.queries + size_t(row) * v.width);
    if (v.store->graph) search_graph(dis, v, k, values, ids);
    else search_lists(dis, v, k, values, ids);
    return dis.calls;
}
} // namespace

API Store* prefix_load(const uint8_t* data, size_t size, int64_t count, int d, int hnsw) {
    try { return new Store(data, size, count, d, hnsw != 0); }
    catch (...) { return nullptr; }
}

API void prefix_free(Store* handle) { delete handle; }

// A null schedule requests exhaustive query diagnostics, without a clock.
// Otherwise measure exactly one search at a time, excluding key dispatch.
API int prefix_search(const View* views, int n, int k, const int32_t* schedule,
                      int warm, float* values, faiss::idx_t* ids, int64_t* output) {
    try {
        if (n <= 0 || k <= 0 || warm < 0 || warm > n) return 1;
        for (int j = 0; j < (schedule ? 2 : 1); ++j) {
            const View& v = views[j];
            if (!v.store || !v.queries || v.width <= 0 || v.width > v.store->owner->d ||
                ((v.width < v.store->owner->d) != (v.inverse != nullptr)) ||
                v.effort <= 0 || (v.store->ivf && size_t(v.effort) > v.store->ivf->nlist))
                return 2;
        }
        for (int i = -warm; i < n; ++i) {
            const auto t = i < 0 ? i + warm : i;
            const int row = schedule ? schedule[2*t] : t;
            const int key = schedule ? schedule[2*t+1] : 0;
            if (row < 0 || row >= n || key < 0 || key > 1) return 3;
            const auto& view = views[key];
            auto* val = values + size_t(t)*k;
            auto* dst = ids + size_t(t)*k;
            if (!schedule) {
                output[t] = search<true>(view, row, k, val, dst);
            } else if (i < 0) {
                search<false>(view, row, k, val, dst);
            } else {
                const auto start = Clock::now();
                search<false>(view, row, k, val, dst);
                output[t] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start).count();
            }
        }
        return 0;
    } catch (...) { return 4; }
}
