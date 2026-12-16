#include "llama-kv-pager.h"

#include "llama-impl.h"

#ifdef LLAMA_KV_PAGER

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "mflashkv/kvcache.hpp"
#if defined(LLAMA_KV_PAGER_SSD_HIP)
#include "mflashkv/hip_kvstore.hpp"
namespace ssd_io = mflashkv::hip;
#elif defined(LLAMA_KV_PAGER_SSD)
#include "mflashkv/cuda_local_kvstore.hpp"
namespace ssd_io = mflashkv::cuda_local;
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mflashkv;

struct llama_kv_pager {
    // one per layer, the userdata of that layer's ops
    // a cache of blocks in one device's memory: slot s holds the rows [s*block_cells, (s + 1)*block_cells) of k and v
    struct dev_cache {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
        ggml_tensor *              k = nullptr;
        ggml_tensor *              v = nullptr;
        // pinned host memory that the blocks of adjacent slots pass through, to go up in one copy. none without
        // a host buffer type: a large copy from pageable memory costs ROCm more than a copy per block
        ggml_backend_buffer_ptr    stage_buf;
        uint8_t *                  stage    = nullptr; // the K rows of stage_n blocks, then their V rows
        uint32_t                   stage_n  = 0;
        std::vector<uint64_t>      id;    // the block in each slot, UINT64_MAX for none
        std::vector<uint64_t>      stamp; // the read that last used the slot
        std::vector<uint8_t>       ref;   // used since the eviction hand last passed
        std::unordered_map<uint64_t, uint32_t> map;
        uint32_t                   hand = 0;
        uint64_t                   gen  = 0; // counts the blocks that left their slots
        uint64_t                   n_resident = 0; // blocks that the resident read in progress asked for
    };

    struct layer {
        llama_kv_pager * pager;
        uint32_t         il;
        // left by the last read for the row list that follows it
        std::vector<int32_t> pick_block; // each pick's block in the read's output, -1 when it is not live
        uint32_t             n_blocks = 0;
        uint32_t             n_il     = 1; // paged layers that one device cache read covers, this one first
        uint32_t             put_n_il = 1; // paged layers that one write covers, this one first
        dev_cache *          dev      = nullptr; // the device cache that its reads fill
        // what llama_kv_pager_dev_resident last answered for this layer, valid while res_gen is the cache's gen
        std::vector<int32_t>  res_first;
        std::vector<uint32_t> res_slot;
        dev_cache *           res_dev = nullptr;
        uint64_t              res_gen = 0;
    };

    llama_kv_pager_geometry geo;
    uint32_t row_bytes   = 0; // one cell's K row
    uint32_t block_bytes = 0; // K rows, then V rows, padded to whole pages
    bool     verify      = false;
    bool     resident    = true;  // LLAMA_KV_PAGER_RESIDENT

    std::unique_ptr<kvcache::Store>      store;
    std::unique_ptr<kvcache::BlockCache> cache;
    std::vector<layer>                   layers;

    uint64_t n_get      = 0; // blocks read by attention
    uint64_t n_verified = 0; // rows compared with the K/V cache
    double   t_put      = 0; // seconds in the ops below, without the copies of their inputs and outputs
    double   t_get      = 0;

    struct timer {
        double & total;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~timer() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    };

    uint32_t                dev_slots = 0; // from LLAMA_KV_PAGER_VRAM_SLOTS
    int64_t                 dev_tail  = 0; // rows after the slots, for rows that are not in a block
    // one per device that holds paged layers, each of dev_slots blocks
    std::vector<std::unique_ptr<dev_cache>> devs;
    bool                    dev_failed = false;
    uint64_t                dev_op     = 0;
    uint64_t                dev_hits   = 0;
    uint64_t                dev_misses = 0;
    uint64_t                dev_resident = 0; // reads that found their blocks without a host operation in the graph
    std::vector<uint32_t>   dev_place; // scratch: the slot of each block of a read
    std::vector<uint64_t>   dev_miss_ids;
    std::vector<size_t>     dev_miss_at;
    std::vector<uint64_t>   res_miss_ids;
    std::vector<size_t>     res_miss_at;

    // scratch
    std::vector<uint8_t>         staging;
    std::vector<uint64_t>        ids;
    std::vector<const uint8_t *> ptrs;
    std::vector<uint32_t>        entries;
    std::vector<ggml_fp16_t>     row;
    std::unordered_map<int32_t, int32_t> seen; // first cell of a block to its place in the read's output
    // the same for a read that covers several layers, by first cell and layer: a batch picks each block many times
    std::vector<uint64_t> seen_op;  // the read that last picked it
    std::vector<int32_t>  seen_at;  // where it is in that read's blocks
    uint64_t              seen_ops = 0;

    ~llama_kv_pager() {
        if (cache) {
            const auto & st = cache->stats();
            // runs at exit, after the logger may be gone
            fprintf(stderr, "llama_kv_pager: blocks read = %" PRIu64 ", hits = %" PRIu64 ", misses = %" PRIu64 ", evictions = %" PRIu64
                    ", written = %" PRIu64 ", rows verified = %" PRIu64 "\n",
                    n_get, st.hits, st.misses, st.evictions, st.writes, n_verified);
            fprintf(stderr, "llama_kv_pager: time storing = %.2f s, reading = %.2f s\n", t_put, t_get);
            if (!devs.empty()) {
                fprintf(stderr, "llama_kv_pager: device cache hits = %" PRIu64 ", misses = %" PRIu64 ", graphs without a host read = %" PRIu64 "\n",
                        dev_hits, dev_misses, dev_resident);
            }
        }
    }

    // a block's number in the store. the first cells of blocks are block_cells apart, so numbering by the cell
    // would use one number in block_cells and fill the numbers of an SSD long before its space. blocks are
    // numbered in the order of their first use instead, and a cell that starts a block again keeps its number
    std::vector<uint32_t> cell_block; // by first cell, UINT32_MAX before the first use
    uint32_t              n_cell_blocks = 0;

    uint64_t block_id(int32_t first_cell, uint32_t il) {
        GGML_ASSERT(first_cell >= 0);
        if ((size_t) first_cell >= cell_block.size()) {
            cell_block.resize((size_t) first_cell + 1, UINT32_MAX);
        }
        uint32_t & block = cell_block[first_cell];
        if (block == UINT32_MAX) {
            block = n_cell_blocks++;
        }
        return (uint64_t) block*geo.n_layer + il;
    }
};

static std::unique_ptr<llama_kv_pager> pager_create(const llama_kv_pager_geometry & geo) {
    const char * mode = std::getenv("LLAMA_KV_PAGER");
    if (mode == nullptr || *mode == '\0') {
        return nullptr;
    }

    auto pager = std::make_unique<llama_kv_pager>();
    pager->geo         = geo;
    pager->row_bytes   = geo.row_elems*sizeof(ggml_fp16_t);
    pager->block_bytes = GGML_PAD(2*geo.block_cells*pager->row_bytes, (uint32_t) kvcache::kPageBytes);

    const char * verify = std::getenv("LLAMA_KV_PAGER_VERIFY");
    pager->verify = verify != nullptr && std::atoi(verify) != 0;

    const char * resident = std::getenv("LLAMA_KV_PAGER_RESIDENT");
    pager->resident = resident == nullptr || std::atoi(resident) != 0;

    const std::string m = mode;
    if (m == "mem") {
        pager->store = std::make_unique<kvcache::MemoryStore>(pager->block_bytes);
    } else if (m.rfind("file:", 0) == 0) {
        const char * direct = std::getenv("LLAMA_KV_PAGER_DIRECT");
        const char * threads = std::getenv("LLAMA_KV_PAGER_THREADS");
        auto file = std::make_unique<kvcache::FileStore>(pager->block_bytes,
                threads != nullptr ? std::max(1, std::atoi(threads)) : 16);
        const int rc = file->open(m.c_str() + 5, direct != nullptr && std::atoi(direct) != 0);
        if (rc != 0) {
            LLAMA_LOG_ERROR("%s: cannot open '%s': %s\n", __func__, m.c_str() + 5, std::strerror(-rc));
            return nullptr;
        }
        pager->store = std::move(file);
#ifdef LLAMA_KV_PAGER_SSD
    } else if (m.rfind("ssd:", 0) == 0) {
        // the SSDs' indices in the mflashkv_target module's bdfs list, in stripe order
        std::vector<uint32_t> controllers;
        for (const char * c = m.c_str() + 4; *c != '\0';) {
            char * end = nullptr;
            controllers.push_back((uint32_t) std::strtoul(c, &end, 10));
            if (end == c || (*end != ',' && *end != '\0')) {
                LLAMA_LOG_ERROR("%s: LLAMA_KV_PAGER=ssd:<n>[,<n>...] takes SSD indices, got '%s'\n", __func__, mode);
                return nullptr;
            }
            c = *end == ',' ? end + 1 : end;
        }
        auto env_is = [](const char * name, const char * value) {
            const char * v = std::getenv(name);
            return v != nullptr && std::strcmp(v, value) == 0;
        };
        const char * gpu = std::getenv("LLAMA_KV_PAGER_GPU");

        ssd_io::StripeOptions options;
        options.gpu         = gpu != nullptr ? std::atoi(gpu) : 0;
        options.controllers = controllers.data();
        options.drives      = (uint32_t) controllers.size();
        // the choices of the MFlashKV examples; the default doorbell path depends on the backend
        if (env_is("MFLASHKV_QUEUE_MEMORY", "host")) {
            options.queue_memory = ssd_io::QueueMemory::Host;
        }
        if (env_is("MFLASHKV_DOORBELL", "relay")) {
            options.doorbell = ssd_io::DoorbellPath::Relay;
        }
        if (env_is("MFLASHKV_DOORBELL", "direct")) {
            options.doorbell = ssd_io::DoorbellPath::Direct;
        }
        auto ssd = std::make_unique<ssd_io::StripeStore>(pager->block_bytes);
        const int rc = ssd->open(options);
        if (rc != 0) {
            LLAMA_LOG_ERROR("%s: cannot open %zu SSDs through /dev/mflashkv_target: %s\n", __func__, controllers.size(), std::strerror(-rc));
            return nullptr;
        }
        LLAMA_LOG_INFO("%s: %zu SSDs, room for %" PRIu64 " blocks, which is %" PRIu64 " cells of context\n", __func__, controllers.size(),
                ssd->blocks(), ssd->blocks()/geo.n_layer*geo.block_cells);
        pager->store = std::move(ssd);
#endif
    } else {
        LLAMA_LOG_ERROR("%s: LLAMA_KV_PAGER must be 'mem', 'file:<path>' or, built with MFlashKV's cuda-local or hip library, 'ssd:<n>[,<n>...]', got '%s'\n", __func__, mode);
        return nullptr;
    }

    const char * slots_env = std::getenv("LLAMA_KV_PAGER_SLOTS");
    const uint32_t slots = slots_env != nullptr ? (uint32_t) std::strtoul(slots_env, nullptr, 10) : 16384;

    pager->cache = std::make_unique<kvcache::BlockCache>(*pager->store, slots, pager->block_bytes);
    if (!pager->cache->valid()) {
        LLAMA_LOG_ERROR("%s: cannot allocate %u blocks of %u bytes\n", __func__, slots, pager->block_bytes);
        return nullptr;
    }

    // a device cache that holds fewer blocks than one read can pick sends that read through the host cache, and
    // one that holds fewer than a token reads in the layers of its device fetches them again for every token
    const char * dev_env = std::getenv("LLAMA_KV_PAGER_VRAM_SLOTS");
    if (dev_env != nullptr && *dev_env != '\0') {
        pager->dev_slots = (uint32_t) std::strtoul(dev_env, nullptr, 10);
        if (pager->dev_slots > 0 && pager->dev_slots < geo.dev_blocks) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_PAGER_VRAM_SLOTS=%u is too low for this model and context size, which need %u blocks. "
                    "A prompt batch that may pick more blocks than the cache holds reads through the slower host cache, and a cache "
                    "smaller than one token's blocks is refilled for every token. Set it to %u or leave it unset\n",
                    __func__, pager->dev_slots, geo.dev_blocks, geo.dev_blocks);
        }
    } else {
        // what the graph asks for is the least that works. more blocks stay cached between the layers of a device
        // and between batches with a few more
        pager->dev_slots = geo.dev_blocks > 0 ? std::max<uint32_t>(geo.dev_blocks, 4096) : 0;
        if (pager->dev_slots > 0) {
            LLAMA_LOG_INFO("%s: LLAMA_KV_PAGER_VRAM_SLOTS is not set, using %u blocks per device (%.1f MiB) for this model and "
                    "context size\n", __func__, pager->dev_slots, pager->dev_slots*(double) pager->block_bytes/1024.0/1024.0);
        }
    }

    pager->layers.resize(geo.n_layer);
    for (uint32_t il = 0; il < geo.n_layer; ++il) {
        pager->layers[il].pager = pager.get();
        pager->layers[il].il    = il;
    }

    LLAMA_LOG_INFO("%s: store = %s, cache = %u blocks of %u bytes (%.1f MiB), %u cells per block%s\n", __func__, mode,
            slots, pager->block_bytes, slots*(double) pager->block_bytes/1024.0/1024.0, geo.block_cells,
            pager->verify ? ", verifying" : "");

    return pager;
}

bool llama_kv_pager_enabled() {
    const char * mode = std::getenv("LLAMA_KV_PAGER");
    return mode != nullptr && *mode != '\0';
}

bool llama_kv_pager_pipeline() {
    const char * pipeline = std::getenv("LLAMA_KV_PAGER_PIPELINE");
    return pipeline != nullptr && std::atoi(pipeline) != 0;
}

uint32_t llama_kv_pager_window(uint32_t n_min) {
    const char * window = std::getenv("LLAMA_KV_PAGER_WINDOW");
    if (!llama_kv_pager_enabled() || window == nullptr) {
        return 0;
    }
    const uint32_t n = (uint32_t) std::strtoul(window, nullptr, 10);
    return n == 0 ? 0 : std::max(n, n_min);
}

llama_kv_pager * llama_kv_pager_get(const llama_kv_pager_geometry & geo) {
    static bool created = false;
    static std::unique_ptr<llama_kv_pager> pager;

    if (!created) {
        created = true;
        pager   = pager_create(geo);
    }

    if (pager == nullptr || pager->geo.block_cells != geo.block_cells || pager->geo.row_elems != geo.row_elems ||
            pager->geo.n_layer != geo.n_layer) {
        return nullptr;
    }

    return pager.get();
}

bool llama_kv_pager_verify(const llama_kv_pager * pager) {
    return pager->verify;
}

// src: k_rows, v_rows, cells
static void pager_op_put(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    const auto * layer = (const llama_kv_pager::layer *) userdata;
    auto & p = *layer->pager;
    llama_kv_pager::timer timer{p.t_put};

    const uint8_t * k_rows = (const uint8_t *) dst->src[0]->data;
    const uint8_t * v_rows = (const uint8_t *) dst->src[1]->data;
    const int32_t * cells  = (const int32_t *) dst->src[2]->data;
    const bool      is_f16 = dst->src[0]->type == GGML_TYPE_F16;
    const size_t    nb_row = dst->src[0]->nb[1];

    const uint32_t bc   = p.geo.block_cells;
    const uint32_t re   = p.geo.row_elems;
    const uint32_t n    = (uint32_t) (ggml_nelements(dst->src[2])/bc); // blocks of one layer
    const uint32_t n_il = layer->put_n_il;

    // at most a cache's worth of blocks per call
    const uint32_t n_chunk = std::min(n*n_il, p.cache->slots());
    p.staging.resize((size_t) n_chunk*p.block_bytes);

    uint32_t e = 0; // layer by layer, the blocks of each
    while (e < n*n_il) {
        p.ids.clear();
        p.ptrs.clear();
        for (; e < n*n_il && p.ids.size() < n_chunk; ++e) {
            const uint32_t  i = e % n;
            const int32_t * c = cells + (size_t) i*bc;
            if (bc > 1 && c[0] == c[1]) {
                continue; // padding
            }
            uint8_t * block = p.staging.data() + p.ids.size()*p.block_bytes;
            const size_t r = (size_t) e*bc; // the block's first row
            if (is_f16) {
                std::memcpy(block,                           k_rows + r*nb_row, (size_t) bc*p.row_bytes);
                std::memcpy(block + (size_t) bc*p.row_bytes, v_rows + r*nb_row, (size_t) bc*p.row_bytes);
                std::memset(block + (size_t) 2*bc*p.row_bytes, 0, p.block_bytes - (size_t) 2*bc*p.row_bytes);
            } else {
                std::memset(block, 0, p.block_bytes);
                for (uint32_t k = 0; k < bc; ++k) {
                    ggml_fp32_to_fp16_row((const float *) (k_rows + (r + k)*nb_row), (ggml_fp16_t *) (block + (size_t)       k *p.row_bytes), re);
                    ggml_fp32_to_fp16_row((const float *) (v_rows + (r + k)*nb_row), (ggml_fp16_t *) (block + (size_t) (bc + k)*p.row_bytes), re);
                }
            }
            p.ids.push_back(p.block_id(c[0], layer->il + e/n));
            p.ptrs.push_back(block);

            // the device cache may hold what this block was before
            for (auto & d : p.devs) {
                const auto dev = d->map.find(p.ids.back());
                if (dev != d->map.end()) {
                    d->id[dev->second] = UINT64_MAX;
                    d->map.erase(dev);
                    ++d->gen;
                }
            }
        }
        if (p.ids.empty()) {
            continue;
        }
        const int rc = p.cache->put(p.ids.data(), p.ptrs.data(), (uint32_t) p.ids.size());
        if (rc == -ENOSPC) {
            GGML_ABORT("llama_kv_pager: the store is full: the context has %u blocks in each of %u layers, of %u bytes each",
                    p.n_cell_blocks, p.geo.n_layer, p.block_bytes);
        }
        if (rc != 0) {
            GGML_ABORT("llama_kv_pager: cannot store %zu blocks of layer %u: %s", p.ids.size(), layer->il, std::strerror(-rc));
        }
    }

    *(float *) dst->data = 0.0f;
}

// src: cells, live, after, tail_k, tail_v, [verify_k, verify_v]
static void pager_op_get(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * layer = (llama_kv_pager::layer *) userdata;
    auto & p = *layer->pager;
    llama_kv_pager::timer timer{p.t_get};

    const int32_t * cells  = (const int32_t *) dst->src[0]->data;
    const float *   live   = (const float *)   dst->src[1]->data;
    const float *   tail_k = (const float *)   dst->src[3]->data;
    const float *   tail_v = (const float *)   dst->src[4]->data;
    const float *   vk     = dst->src[5] != nullptr ? (const float *) dst->src[5]->data : nullptr;
    const float *   vv     = dst->src[6] != nullptr ? (const float *) dst->src[6]->data : nullptr;

    const uint32_t bc      = p.geo.block_cells;
    const uint32_t re      = p.geo.row_elems;
    const size_t   n_picks = (size_t) ggml_nelements(dst->src[0])/bc;
    const size_t   n_tail  = (size_t) dst->src[3]->ne[1];
    const size_t   n_rows  = (size_t) dst->ne[1];
    const size_t   n_max   = (n_rows - n_tail)/bc;

    uint8_t * k_out = (uint8_t *) dst->data;
    uint8_t * v_out = k_out + n_rows*p.row_bytes;

    // the blocks picked by any token, each once, in the order of their first pick
    p.seen.clear();
    p.ids.clear();
    p.entries.clear();
    layer->pick_block.resize(n_picks);
    for (size_t e = 0; e < n_picks; ++e) {
        if (live[e*bc] == 0.0f) {
            layer->pick_block[e] = -1;
            continue;
        }
        const int32_t first = cells[e*bc];
        const auto found = p.seen.emplace(first, (int32_t) p.ids.size());
        if (found.second) {
            p.ids.push_back(p.block_id(first, layer->il));
            p.entries.push_back((uint32_t) e);
        }
        layer->pick_block[e] = found.first->second;
    }
    const size_t n_blocks = p.ids.size();
    GGML_ASSERT(n_blocks <= n_max);
    layer->n_blocks = (uint32_t) n_blocks;

    // padding reads row 0 under a -inf mask, so it has to hold finite values
    if (n_blocks == 0 && n_rows > 0) {
        std::memset(k_out, 0, p.row_bytes);
        std::memset(v_out, 0, p.row_bytes);
    }

    // at most a cache's worth of blocks per call
    const size_t n_chunk = std::min<size_t>(n_blocks, p.cache->slots());
    p.ptrs.resize(n_chunk);
    for (size_t i = 0; i < n_blocks; i += n_chunk) {
        const size_t n = std::min(n_chunk, n_blocks - i);
        const int rc = p.cache->acquire(p.ids.data() + i, (uint32_t) n, p.ptrs.data());
        if (rc != 0) {
            GGML_ABORT("llama_kv_pager: cannot read %zu blocks of layer %u: %s", n, layer->il, std::strerror(-rc));
        }
        for (size_t j = 0; j < n; ++j) {
            const size_t r = (i + j)*bc;
            std::memcpy(k_out + r*p.row_bytes, p.ptrs[j],                             (size_t) bc*p.row_bytes);
            std::memcpy(v_out + r*p.row_bytes, p.ptrs[j] + (size_t) bc*p.row_bytes, (size_t) bc*p.row_bytes);
        }
    }
    p.n_get += n_blocks;

    // the rows that are not in a block yet follow the last possible block
    for (size_t r = 0; r < n_tail; ++r) {
        ggml_fp32_to_fp16_row(tail_k + r*re, (ggml_fp16_t *) (k_out + (n_max*bc + r)*p.row_bytes), re);
        ggml_fp32_to_fp16_row(tail_v + r*re, (ggml_fp16_t *) (v_out + (n_max*bc + r)*p.row_bytes), re);
    }

    if (vk == nullptr || vv == nullptr) {
        return;
    }
    p.row.resize(re);
    for (size_t i = 0; i < n_blocks; ++i) {
        for (uint32_t k = 0; k < bc; ++k) {
            const size_t src = (size_t) p.entries[i]*bc + k;
            const size_t r   = i*bc + k;
            ggml_fp32_to_fp16_row(vk + src*re, p.row.data(), re);
            const bool k_ok = std::memcmp(p.row.data(), k_out + r*p.row_bytes, p.row_bytes) == 0;
            ggml_fp32_to_fp16_row(vv + src*re, p.row.data(), re);
            const bool v_ok = std::memcmp(p.row.data(), v_out + r*p.row_bytes, p.row_bytes) == 0;
            if (!k_ok || !v_ok) {
                GGML_ABORT("llama_kv_pager: layer %u cell %d differs from the K/V cache (%s)", layer->il, cells[src],
                        k_ok ? "V" : v_ok ? "K" : "K and V");
            }
            ++p.n_verified;
        }
    }
}

// src: kv, live, [tail_idx]
static void pager_op_rows(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    const auto * layer = (const llama_kv_pager::layer *) userdata;
    const auto & p = *layer->pager;

    const ggml_tensor * kv   = dst->src[0];
    const float *       live = (const float *) dst->src[1]->data;
    int32_t *           rows = (int32_t *) dst->data;

    const int64_t bc       = p.geo.block_cells;
    const int64_t n_all    = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const int64_t n_picks  = (int64_t) layer->pick_block.size()/n_tokens; // per token
    const int32_t * tail_idx = dst->src[2] != nullptr ? (const int32_t *) dst->src[2]->data : nullptr;
    const int64_t n_tail   = tail_idx != nullptr ? dst->src[2]->ne[0] : kv->src[3]->ne[1]/n_tokens;
    const int64_t tail_0   = kv->ne[1] - kv->src[3]->ne[1];

    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t *     out = rows + t*n_all;
        const float * on  = live + t*n_all;
        int64_t i = 0;
        for (int64_t e = 0; e < n_picks; ++e) {
            const int32_t b = layer->pick_block[t*n_picks + e];
            for (int64_t k = 0; k < bc; ++k, ++i) {
                out[i] = b < 0 ? -1 : (int32_t) (b*bc + k);
            }
        }
        for (int64_t j = 0; j < n_tail; ++j, ++i) {
            const int64_t r = tail_idx != nullptr ? tail_idx[t*n_tail + j] : t*n_tail + j;
            out[i] = on[i] == 0.0f || r < 0 ? -1 : (int32_t) (tail_0 + r);
        }
        for (; i < n_all; ++i) {
            out[i] = -1;
        }
    }
}

ggml_tensor * llama_kv_pager_build_put(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * k_rows,
        ggml_tensor    * v_rows,
        ggml_tensor    * cells,
        int              il,
        int              n_il) {
    GGML_ASSERT((k_rows->type == GGML_TYPE_F32 || k_rows->type == GGML_TYPE_F16) && v_rows->type == k_rows->type && cells->type == GGML_TYPE_I32);
    GGML_ASSERT(k_rows->ne[0] == pager->geo.row_elems && v_rows->ne[0] == pager->geo.row_elems);
    GGML_ASSERT(n_il >= 1 && il + n_il <= (int) pager->layers.size());
    GGML_ASSERT(k_rows->ne[1] == ggml_nelements(cells)*n_il && v_rows->ne[1] == ggml_nelements(cells)*n_il);
    GGML_ASSERT(ggml_nelements(k_rows) == k_rows->ne[0]*k_rows->ne[1] && ggml_nelements(v_rows) == v_rows->ne[0]*v_rows->ne[1]);
    GGML_ASSERT(ggml_nelements(cells) % pager->geo.block_cells == 0);
    GGML_ASSERT(k_rows->type != GGML_TYPE_F16 || k_rows->nb[1] == pager->row_bytes);
    pager->layers[il].put_n_il = (uint32_t) n_il;

    ggml_tensor * args[] = { k_rows, v_rows, cells };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 3, pager_op_put, 1, &pager->layers[il]);
}

ggml_tensor * llama_kv_pager_build_get(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * cells,
        ggml_tensor    * live,
        ggml_tensor    * after,
        ggml_tensor    * tail_k,
        ggml_tensor    * tail_v,
        int64_t          n_blocks_max,
        ggml_tensor    * verify_k,
        ggml_tensor    * verify_v,
        int              il) {
    const int64_t n_cells = ggml_nelements(cells);
    GGML_ASSERT(cells->type == GGML_TYPE_I32 && live->type == GGML_TYPE_F32 && ggml_nelements(live) == n_cells);
    GGML_ASSERT(n_cells % pager->geo.block_cells == 0);
    GGML_ASSERT(tail_k->type == GGML_TYPE_F32 && tail_v->type == GGML_TYPE_F32);
    GGML_ASSERT(tail_k->ne[0] == pager->geo.row_elems && tail_v->ne[0] == pager->geo.row_elems && tail_k->ne[1] == tail_v->ne[1]);

    ggml_tensor * args[] = { cells, live, after, tail_k, tail_v, verify_k, verify_v };
    const int n_args = verify_k != nullptr && verify_v != nullptr ? 7 : 5;
    if (n_args == 7) {
        GGML_ASSERT(verify_k->type == GGML_TYPE_F32 && verify_v->type == GGML_TYPE_F32);
        GGML_ASSERT(verify_k->ne[0] == pager->geo.row_elems && verify_k->ne[1] == n_cells);
        GGML_ASSERT(verify_v->ne[0] == pager->geo.row_elems && verify_v->ne[1] == n_cells);
    }
    const int64_t n_rows = n_blocks_max*pager->geo.block_cells + tail_k->ne[1];
    return ggml_custom_4d(ctx, GGML_TYPE_F16, pager->geo.row_elems, n_rows, 2, 1, args, n_args, pager_op_get, 1, &pager->layers[il]);
}

ggml_tensor * llama_kv_pager_build_rows(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * kv,
        ggml_tensor    * live,
        int              il,
        ggml_tensor    * tail_idx) {
    GGML_ASSERT(live->type == GGML_TYPE_F32);
    const int64_t n_tokens = kv->src[0]->ne[1];
    GGML_ASSERT(live->ne[1] == n_tokens);
    if (tail_idx != nullptr) {
        GGML_ASSERT(tail_idx->type == GGML_TYPE_I32 && tail_idx->ne[1] == n_tokens);
    } else {
        GGML_ASSERT(kv->src[3]->ne[1] % n_tokens == 0);
    }
    const int64_t n_tail = tail_idx != nullptr ? tail_idx->ne[0] : kv->src[3]->ne[1]/n_tokens;
    GGML_ASSERT(live->ne[0] >= kv->src[0]->ne[0] + n_tail);

    ggml_tensor * args[] = { kv, live, tail_idx };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, live->ne[0], n_tokens, 1, 1, args, tail_idx != nullptr ? 3 : 2, pager_op_rows, 1, &pager->layers[il]);
}

static llama_kv_pager::dev_cache * pager_dev_init(llama_kv_pager * pager, ggml_backend_buffer_type_t buft, int64_t n_tail) {
    if (pager->dev_slots == 0) {
        return nullptr;
    }
    for (auto & d : pager->devs) {
        if (d->buft == buft) {
            return n_tail <= pager->dev_tail ? d.get() : nullptr;
        }
    }
    if (pager->dev_failed || (!pager->devs.empty() && n_tail > pager->dev_tail)) {
        return nullptr;
    }
    // the caches of all devices have the same rows, so that one row list suits any of them
    if (!pager->devs.empty()) {
        n_tail = pager->dev_tail;
    }

    auto d = std::make_unique<llama_kv_pager::dev_cache>();
    ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
    d->buft = buft;
    d->ctx.reset(ggml_init(params));
    const int64_t n_rows = (int64_t) pager->dev_slots*pager->geo.block_cells + n_tail;
    if (n_rows > (1 << 24)) {
        // graphs compute its row numbers in F32
        LLAMA_LOG_ERROR("%s: LLAMA_KV_PAGER_VRAM_SLOTS=%u is more than %d blocks of %u cells, using the host cache alone\n", __func__,
                pager->dev_slots, (int) (((1 << 24) - n_tail)/pager->geo.block_cells), pager->geo.block_cells);
        pager->dev_failed = true;
        return nullptr;
    }
    d->k = ggml_new_tensor_2d(d->ctx.get(), GGML_TYPE_F16, pager->geo.row_elems, n_rows);
    d->v = ggml_new_tensor_2d(d->ctx.get(), GGML_TYPE_F16, pager->geo.row_elems, n_rows);
    ggml_set_name(d->k, "kv_pager_dev_k");
    ggml_set_name(d->v, "kv_pager_dev_v");
    d->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d->ctx.get(), buft));
    if (d->buf == nullptr) {
        LLAMA_LOG_ERROR("%s: cannot allocate a device cache of %u blocks in %s, using the host cache alone. "
                "A lower LLAMA_KV_PAGER_VRAM_SLOTS may fit\n", __func__,
                pager->dev_slots, ggml_backend_buft_name(buft));
        pager->dev_failed = true;
        return nullptr;
    }
    {
        const size_t   half    = (size_t) pager->geo.block_cells*pager->row_bytes;
        const uint32_t stage_n = std::min<uint32_t>(pager->dev_slots, 64);
        ggml_backend_dev_t         dev       = ggml_backend_buft_get_device(buft);
        ggml_backend_buffer_type_t host_buft = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft != nullptr) {
            d->stage_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, 2*stage_n*half));
        }
        if (d->stage_buf != nullptr) {
            d->stage   = (uint8_t *) ggml_backend_buffer_get_base(d->stage_buf.get());
            d->stage_n = stage_n;
        }
    }
    // padding reads row 0 under a -inf mask, so it has to hold finite values
    ggml_backend_buffer_clear(d->buf.get(), 0);

    pager->dev_tail = n_tail;
    d->id.assign(pager->dev_slots, UINT64_MAX);
    d->stamp.assign(pager->dev_slots, 0);
    d->ref.assign(pager->dev_slots, 0);

    LLAMA_LOG_INFO("%s: device cache = %u blocks in %s (%.1f MiB)\n", __func__, pager->dev_slots, ggml_backend_buft_name(buft),
            ggml_backend_buffer_get_size(d->buf.get())/1024.0/1024.0);
    pager->devs.push_back(std::move(d));
    return pager->devs.back().get();
}

ggml_tensor * llama_kv_pager_dev_k(llama_kv_pager * pager, ggml_backend_buffer_type_t buft, int64_t n_tail) {
    auto * d = pager_dev_init(pager, buft, n_tail);
    return d != nullptr ? d->k : nullptr;
}

ggml_tensor * llama_kv_pager_dev_v(llama_kv_pager * pager, ggml_backend_buffer_type_t buft, int64_t n_tail) {
    auto * d = pager_dev_init(pager, buft, n_tail);
    return d != nullptr ? d->v : nullptr;
}

int64_t llama_kv_pager_dev_tail_first(const llama_kv_pager * pager) {
    return (int64_t) pager->dev_slots*pager->geo.block_cells;
}

uint32_t llama_kv_pager_dev_slots(const llama_kv_pager * pager) {
    return !pager->devs.empty() ? pager->dev_slots : 0;
}

// src: first, live, after or first, [verify_k, verify_v]
// brings the blocks p.dev_miss_ids into the device cache d through the host cache, at most as many as the host
// cache holds. each takes a slot that the read `op` does not use, and p.dev_place[p.dev_miss_at[j]] says which
static void pager_dev_fetch(llama_kv_pager & p, llama_kv_pager::dev_cache & d, uint64_t op, uint32_t il) {
    std::vector<uint64_t> & miss_ids = p.dev_miss_ids;
    std::vector<size_t> &   miss_at  = p.dev_miss_at;
    if (miss_ids.empty()) {
        return;
    }
    const size_t half = (size_t) p.geo.block_cells*p.row_bytes; // the K rows of a block, its V rows follow
    p.ptrs.resize(miss_ids.size());
    const int rc = p.cache->acquire(miss_ids.data(), (uint32_t) miss_ids.size(), p.ptrs.data());
    if (rc != 0) {
        GGML_ABORT("llama_kv_pager: cannot read %zu blocks of layer %u: %s", miss_ids.size(), il, std::strerror(-rc));
    }
    // the blocks of adjacent slots go up in one copy: the hand passes over a cache that is not full slot by slot
    uint32_t run_0 = 0;
    uint32_t run_n = 0;
    auto flush = [&]() {
        if (run_n > 0) {
            ggml_backend_tensor_set(d.k, d.stage,                           (size_t) run_0*half, (size_t) run_n*half);
            ggml_backend_tensor_set(d.v, d.stage + (size_t) d.stage_n*half, (size_t) run_0*half, (size_t) run_n*half);
        }
        run_n = 0;
    };
    for (size_t j = 0; j < miss_ids.size(); ++j) {
        uint32_t slot;
        for (;;) {
            slot = d.hand;
            d.hand = (d.hand + 1) % p.dev_slots;
            if (d.stamp[slot] == op) {
                continue;
            }
            if (d.id[slot] != UINT64_MAX && d.ref[slot]) {
                d.ref[slot] = 0;
                continue;
            }
            break;
        }
        if (d.id[slot] != UINT64_MAX) {
            d.map.erase(d.id[slot]);
            ++d.gen;
        }
        d.id[slot]    = miss_ids[j];
        d.stamp[slot] = op;
        d.ref[slot]   = 1;
        d.map[miss_ids[j]] = slot;
        p.dev_place[miss_at[j]] = slot;
        ++p.dev_misses;
        if (d.stage == nullptr) {
            ggml_backend_tensor_set(d.k, p.ptrs[j],        (size_t) slot*half, half);
            ggml_backend_tensor_set(d.v, p.ptrs[j] + half, (size_t) slot*half, half);
            continue;
        }
        if (run_n == d.stage_n || (run_n > 0 && slot != run_0 + run_n)) {
            flush();
        }
        if (run_n == 0) {
            run_0 = slot;
        }
        std::memcpy(d.stage + (size_t)             run_n *half, p.ptrs[j],        half);
        std::memcpy(d.stage + (size_t) (d.stage_n + run_n)*half, p.ptrs[j] + half, half);
        ++run_n;
    }
    flush();
    miss_ids.clear();
    miss_at.clear();
}

static void pager_op_slots_dev(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * layer = (llama_kv_pager::layer *) userdata;
    auto & p = *layer->pager;
    auto & d = *layer->dev;
    llama_kv_pager::timer timer{p.t_get};

    const int32_t * first = (const int32_t *) dst->src[0]->data;
    const float *   live  = (const float *)   dst->src[1]->data;
    const float *   vk    = dst->src[3] != nullptr ? (const float *) dst->src[3]->data : nullptr;
    const float *   vv    = dst->src[4] != nullptr ? (const float *) dst->src[4]->data : nullptr;
    float *         out   = (float *) dst->data;

    const int64_t  bc      = p.geo.block_cells;
    const uint32_t re      = p.geo.row_elems;
    const int64_t  n_picks = ggml_nelements(dst); // of all tokens
    const int64_t  n_col   = dst->ne[0];          // of one token and layer
    const size_t   half    = (size_t) bc*p.row_bytes; // the K rows of a block, its V rows follow

    // the blocks picked by any token, each once, in the order of their first pick
    p.ids.clear();
    p.entries.clear();
    layer->pick_block.resize(n_picks);
    const uint64_t seen_op = ++p.seen_ops;
    const size_t   n_il    = layer->n_il;
    for (int64_t e = 0; e < n_picks; ++e) {
        if (live[e] == 0.0f) {
            layer->pick_block[e] = -1;
            continue;
        }
        // the cells of the layers of one read are the same, so tell their blocks apart by the layer
        GGML_ASSERT(first[e] >= 0);
        const size_t il  = (size_t) (e/n_col) % n_il;
        const size_t key = (size_t) first[e]*n_il + il;
        if (key >= p.seen_op.size()) {
            p.seen_op.resize(((size_t) first[e] + 1)*n_il*2, 0);
            p.seen_at.resize(p.seen_op.size());
        }
        if (p.seen_op[key] != seen_op) {
            p.seen_op[key] = seen_op;
            p.seen_at[key] = (int32_t) p.ids.size();
            p.ids.push_back(p.block_id(first[e], layer->il + (uint32_t) il));
            p.entries.push_back((uint32_t) e);
        }
        layer->pick_block[e] = p.seen_at[key];
    }
    const size_t n_blocks = p.ids.size();
    if (n_blocks > p.dev_slots) {
        GGML_ABORT("llama_kv_pager: one read picked %zu blocks, LLAMA_KV_PAGER_VRAM_SLOTS=%u holds fewer: raise it or lower the batch size",
                n_blocks, p.dev_slots);
    }
    p.n_get += n_blocks;

    // the blocks that are in the device cache stay where they are
    const uint64_t op = ++p.dev_op;
    p.dev_place.assign(n_blocks, UINT32_MAX);
    for (size_t i = 0; i < n_blocks; ++i) {
        const auto found = d.map.find(p.ids[i]);
        if (found != d.map.end()) {
            p.dev_place[i] = found->second;
            d.stamp[found->second] = op;
            d.ref[found->second]   = 1;
            ++p.dev_hits;
        }
    }

    // the others come through the host cache and take the place of blocks that this read does not use
    const size_t n_chunk = std::min<size_t>(n_blocks, p.cache->slots());
    std::vector<uint64_t> & miss_ids = p.dev_miss_ids;
    std::vector<size_t> &   miss_at  = p.dev_miss_at;
    miss_ids.clear();
    miss_at.clear();
    auto fetch = [&]() {
        pager_dev_fetch(p, d, op, layer->il);
    };
    for (size_t i = 0; i < n_blocks; ++i) {
        if (p.dev_place[i] == UINT32_MAX) {
            miss_ids.push_back(p.ids[i]);
            miss_at.push_back(i);
            if (miss_ids.size() == n_chunk) {
                fetch();
            }
        }
    }
    fetch();

    for (int64_t e = 0; e < n_picks; ++e) {
        const int32_t b = layer->pick_block[e];
        out[e] = b < 0 ? 0.0f : (float) ((int64_t) p.dev_place[b]*bc);
    }

    if (vk == nullptr || vv == nullptr) {
        return;
    }
    p.row.resize(re);
    p.staging.resize(2*half);
    for (size_t i = 0; i < n_blocks; ++i) {
        ggml_backend_tensor_get(d.k, p.staging.data(),        (size_t) p.dev_place[i]*half, half);
        ggml_backend_tensor_get(d.v, p.staging.data() + half, (size_t) p.dev_place[i]*half, half);
        for (int64_t k = 0; k < bc; ++k) {
            const size_t src = (size_t) p.entries[i]*bc + k;
            ggml_fp32_to_fp16_row(vk + src*re, p.row.data(), re);
            const bool k_ok = std::memcmp(p.row.data(), p.staging.data() + k*p.row_bytes, p.row_bytes) == 0;
            ggml_fp32_to_fp16_row(vv + src*re, p.row.data(), re);
            const bool v_ok = std::memcmp(p.row.data(), p.staging.data() + half + k*p.row_bytes, p.row_bytes) == 0;
            if (!k_ok || !v_ok) {
                GGML_ABORT("llama_kv_pager: layer %u cell %d differs from the K/V cache (%s)", layer->il + (uint32_t) ((p.entries[i]/n_col) % layer->n_il), first[p.entries[i]] + (int) k,
                        k_ok ? "V" : v_ok ? "K" : "K and V");
            }
            ++p.n_verified;
        }
    }
}

ggml_tensor * llama_kv_pager_build_slots_dev(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * dev_k,
        ggml_tensor    * first,
        ggml_tensor    * live,
        ggml_tensor    * after,
        ggml_tensor    * verify_k,
        ggml_tensor    * verify_v,
        int              il,
        int              n_il) {
    llama_kv_pager::dev_cache * dev = nullptr;
    for (auto & d : pager->devs) {
        if (d->k == dev_k) {
            dev = d.get();
        }
    }
    GGML_ASSERT(dev != nullptr);
    for (int i = 0; i < n_il; ++i) {
        pager->layers[il + i].dev = dev;
    }
    GGML_ASSERT(n_il >= 1 && il + n_il <= (int) pager->layers.size() && first->ne[1] % n_il == 0);
    pager->layers[il].n_il = (uint32_t) n_il;
    GGML_ASSERT(first->type == GGML_TYPE_I32 && live->type == GGML_TYPE_F32);
    GGML_ASSERT(first->ne[0] == live->ne[0] && first->ne[1] == live->ne[1] && ggml_nelements(first) == first->ne[0]*first->ne[1]);

    ggml_tensor * args[] = { first, live, after != nullptr ? after : first, verify_k, verify_v };
    const int n_args = verify_k != nullptr && verify_v != nullptr ? 5 : 3;
    if (n_args == 5) {
        const int64_t n_cells = ggml_nelements(first)*pager->geo.block_cells;
        GGML_ASSERT(verify_k->type == GGML_TYPE_F32 && verify_v->type == GGML_TYPE_F32);
        GGML_ASSERT(verify_k->ne[0] == pager->geo.row_elems && verify_k->ne[1] == n_cells);
        GGML_ASSERT(verify_v->ne[0] == pager->geo.row_elems && verify_v->ne[1] == n_cells);
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, first->ne[0], first->ne[1], 1, 1, args, n_args, pager_op_slots_dev, 1, &pager->layers[il]);
}

bool llama_kv_pager_dev_resident_enabled(const llama_kv_pager * pager) {
    return pager->resident;
}

void llama_kv_pager_dev_resident_begin(llama_kv_pager * pager) {
    ++pager->dev_op;
    ++pager->dev_resident;
    for (auto & d : pager->devs) {
        d->n_resident = 0;
    }
}

void llama_kv_pager_dev_resident(
        llama_kv_pager * pager,
        ggml_tensor    * dev_k,
        const int32_t  * first,
        int64_t          n,
        int              il,
        int              n_il,
        float          * rows) {
    auto & p = *pager;
    llama_kv_pager::dev_cache * dev = nullptr;
    for (auto & d : p.devs) {
        if (d->k == dev_k) {
            dev = d.get();
        }
    }
    GGML_ASSERT(dev != nullptr && n_il >= 1 && il >= 0 && il + n_il <= (int) p.layers.size());
    auto & d = *dev;
    llama_kv_pager::timer timer{p.t_get};

    const uint64_t op      = p.dev_op;
    const int64_t  bc      = p.geo.block_cells;
    const size_t   n_chunk = p.cache->slots();

    // a block that this layer asked for before is where it was, unless a block left the cache since then. every
    // block that is there is marked as used by this read before another one comes in and takes a slot
    std::vector<uint64_t> & miss_ids = p.res_miss_ids;
    std::vector<size_t> &   miss_at  = p.res_miss_at;
    miss_ids.clear();
    miss_at.clear();
    p.dev_place.assign((size_t) n*n_il, UINT32_MAX);
    for (int i = 0; i < n_il; ++i) {
        auto & l = p.layers[il + i];
        if (l.res_dev != dev || l.res_gen != d.gen || (int64_t) l.res_first.size() != n) {
            l.res_first.assign(n, -1);
            l.res_slot.assign(n, 0);
            l.res_dev = dev;
        }
        for (int64_t b = 0; b < n; ++b) {
            const size_t e = (size_t) i*n + b;
            if (first[b] < 0) {
                continue;
            }
            if (++d.n_resident > p.dev_slots) {
                GGML_ABORT("llama_kv_pager: the blocks of the paged layers of one device do not fit LLAMA_KV_PAGER_VRAM_SLOTS=%u", p.dev_slots);
            }
            if (l.res_first[b] == first[b]) {
                p.dev_place[e] = l.res_slot[b];
            } else {
                const uint64_t id    = p.block_id(first[b], (uint32_t) (il + i));
                const auto     found = d.map.find(id);
                if (found == d.map.end()) {
                    miss_ids.push_back(id);
                    miss_at.push_back(e);
                    continue;
                }
                p.dev_place[e] = found->second;
            }
            d.stamp[p.dev_place[e]] = op;
            d.ref[p.dev_place[e]]   = 1;
        }
    }
    for (size_t i = 0; i < miss_ids.size(); i += n_chunk) {
        const size_t n_part = std::min(n_chunk, miss_ids.size() - i);
        p.dev_miss_ids.assign(miss_ids.begin() + i, miss_ids.begin() + i + n_part);
        p.dev_miss_at.assign(miss_at.begin() + i, miss_at.begin() + i + n_part);
        pager_dev_fetch(p, d, op, (uint32_t) il);
    }

    for (int i = 0; i < n_il; ++i) {
        auto & l = p.layers[il + i];
        for (int64_t b = 0; b < n; ++b) {
            const size_t e = (size_t) i*n + b;
            l.res_first[b] = first[b] < 0 ? -1 : first[b];
            l.res_slot[b]  = first[b] < 0 ? 0 : p.dev_place[e];
            rows[e] = first[b] < 0 ? 0.0f : (float) ((int64_t) p.dev_place[e]*bc);
        }
        // the blocks that left the cache during this read were not of this read
        l.res_gen = d.gen;
    }
}

#else // LLAMA_KV_PAGER

bool llama_kv_pager_enabled() {
    return false;
}

bool llama_kv_pager_pipeline() {
    return false;
}

uint32_t llama_kv_pager_window(uint32_t) {
    return 0;
}

llama_kv_pager * llama_kv_pager_get(const llama_kv_pager_geometry &) {
    return nullptr;
}

bool llama_kv_pager_verify(const llama_kv_pager *) {
    return false;
}

ggml_tensor * llama_kv_pager_build_put(ggml_context *, llama_kv_pager *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int, int) {
    return nullptr;
}

ggml_tensor * llama_kv_pager_build_get(ggml_context *, llama_kv_pager *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        int64_t, ggml_tensor *, ggml_tensor *, int) {
    return nullptr;
}

ggml_tensor * llama_kv_pager_build_rows(ggml_context *, llama_kv_pager *, ggml_tensor *, ggml_tensor *, int, ggml_tensor *) {
    return nullptr;
}

ggml_tensor * llama_kv_pager_dev_k(llama_kv_pager *, ggml_backend_buffer_type_t, int64_t) {
    return nullptr;
}

ggml_tensor * llama_kv_pager_dev_v(llama_kv_pager *, ggml_backend_buffer_type_t, int64_t) {
    return nullptr;
}

int64_t llama_kv_pager_dev_tail_first(const llama_kv_pager *) {
    return 0;
}

uint32_t llama_kv_pager_dev_slots(const llama_kv_pager *) {
    return 0;
}

ggml_tensor * llama_kv_pager_build_slots_dev(ggml_context *, llama_kv_pager *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *, int, int) {
    return nullptr;
}

bool llama_kv_pager_dev_resident_enabled(const llama_kv_pager *) {
    return false;
}

void llama_kv_pager_dev_resident_begin(llama_kv_pager *) {
}

void llama_kv_pager_dev_resident(llama_kv_pager *, ggml_tensor *, const int32_t *, int64_t, int, int, float *) {
}

#endif // LLAMA_KV_PAGER
