#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

// llama_kv_pager
//
// Serves the K/V rows of sparse attention blocks from a bounded block cache in front of a store that
// holds the whole history (MFlashKV, https://github.com/dimon777/MFlashKV). A block is the K and V
// rows of a group of consecutive cells of one layer. The graph writes each block when it completes and
// reads the blocks its indexer picks, so attention never needs the full K/V cache tensor.
//
// Enabled by LLAMA_KV_PAGER in a build with LLAMA_MFLASHKV_DIR set:
//   mem               the store is host memory
//   file:<path>       a file or block device
//   ssd:<n>[,<n>...]  SSDs owned by MFlashKV's mflashkv_target module, striped in the listed order. the GPU
//                     issues their NVMe commands. needs a CUDA build with MFlashKV's `make cuda-local` or a
//                     HIP build with its `make hip`, and CAP_SYS_RAWIO. LLAMA_KV_PAGER_GPU selects the GPU
//                     (default 0)
//   LLAMA_KV_PAGER_SLOTS=N    blocks the cache holds (default 16384)
//   LLAMA_KV_PAGER_VRAM_SLOTS=N  blocks of a second cache in the memory of the device that runs attention, in front
//                             of the first. attention reads its rows in place, so a block found there is not
//                             copied anywhere. a batch that may pick more blocks than it holds uses the first
//                             cache alone. unset takes what the model's graph asks for, where it does: the
//                             most blocks that one read can pick at the context size, and at least what one
//                             token reads in the paged layers of a device, and no fewer than 4096. a value
//                             below what the graph asks for is warned about. 0 turns the second cache off
//   LLAMA_KV_PAGER_RESIDENT=0 a single token finds its blocks through a host operation in every paged layer, as a
//                             batch does. by default it needs none while the second cache holds every finished
//                             block of the paged layers of its device: the blocks of the context times those layers
//   LLAMA_KV_PAGER_PIPELINE=1 keep pipeline parallelism over several devices. it is off with a pager: the scheduler
//                             then holds four copies of every tensor that crosses between a device and the host
//                             and reuses none, which is over 1 GiB of pinned memory for the blocks a batch stores,
//                             allocated again for most batches. without it a single token takes about 2% longer
//   LLAMA_KV_PAGER_DIRECT=1   file store bypasses the page cache
//   LLAMA_KV_PAGER_THREADS=N  threads that read and write the file store at once (default 16)
//   LLAMA_KV_PAGER_VERIFY=1   compare the paged rows with the K/V cache tensor, for decoding without a window
//   LLAMA_KV_PAGER_WINDOW=N   keep the K/V rows of the newest N cells only: the K/V cache tensors shrink from
//                             the context size to N rows, and a sequence can then only be removed as a whole

struct llama_kv_pager;

struct llama_kv_pager_geometry {
    uint32_t block_cells; // cells per block
    uint32_t row_elems;   // F16 elements of one cell's K row, V rows have the same size
    uint32_t n_layer;     // layers that are paged, the il of the calls below counts them
    // blocks that a device cache has to hold, 0 when the graph does not say: the most that one read can pick at
    // the size of the context, and what one token reads in all the paged layers of a device. it sizes the device
    // cache when LLAMA_KV_PAGER_VRAM_SLOTS is not set and is not compared between graphs
    uint32_t dev_blocks = 0;
};

// whether LLAMA_KV_PAGER asks for a pager in this build
bool llama_kv_pager_enabled();

// whether LLAMA_KV_PAGER_PIPELINE=1 keeps pipeline parallelism with a pager
bool llama_kv_pager_pipeline();

// rows of the K/V cache tensors asked for by LLAMA_KV_PAGER_WINDOW, at least n_min. 0 keeps a row per cell
uint32_t llama_kv_pager_window(uint32_t n_min);

// the process-wide pager, or nullptr when it is disabled or was created with another geometry
llama_kv_pager * llama_kv_pager_get(const llama_kv_pager_geometry & geo);

bool llama_kv_pager_verify(const llama_kv_pager * pager);

// store the blocks listed in cells, I32 [block_cells*n], from their rows, F16 or F32 [row_elems, block_cells*n*n_il]
// one call can cover n_il paged layers that share their cells, such as the head groups of a layer: the rows of
// layer il + i follow those of layer il + i - 1. F16 rows are stored as they are
// an entry that repeats one cell is padding and is skipped
// returns a tensor that later reads take as an input, to run after this write
ggml_tensor * llama_kv_pager_build_put(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * k_rows,
        ggml_tensor    * v_rows,
        ggml_tensor    * cells,
        int              il,
        int              n_il = 1);

// reads the blocks that the tokens of a ubatch picked, each block once
// cells:  I32 [block_cells*n_picks, n_tokens], the member cells of each token's picks
// live:   F32 of the same shape, a pick whose first entry is zero is skipped
// tail_k, tail_v: F32 [row_elems, n_tail*n_tokens], rows that are not in a block yet
// verify_k, verify_v: optional F32 [row_elems, block_cells*n_picks*n_tokens] rows to compare with
// returns F16 [row_elems, block_cells*n_blocks_max + n_tail*n_tokens, 2]: K rows, then V rows, the blocks
// first and the tail rows last. n_blocks_max bounds the distinct live blocks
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
        int              il);

// the rows of kv, the result of llama_kv_pager_build_get, that each token attends to, for ggml_flash_attn_ext_rows
// live: F32 [n_all, n_tokens], per token its picks' cells, then its n_tail tail rows, then padding
// tail_idx: optional I32 [n_tail, n_tokens], for tokens that share tail rows: which of the tail rows given to
// llama_kv_pager_build_get each of a token's tail entries is, negative for none. without it every token has
// its own n_tail tail rows, in token order
// returns I32 [n_all, n_tokens], -1 where live is zero
ggml_tensor * llama_kv_pager_build_rows(
        ggml_context   * ctx,
        llama_kv_pager * pager,
        ggml_tensor    * kv,
        ggml_tensor    * live,
        int              il,
        ggml_tensor    * tail_idx = nullptr);

// device cache
//
// The cache above is host memory: every read copies the picked blocks to the device that runs attention. A
// device cache keeps blocks in that device's memory and attention reads them there through a row list, so
// only a block that is not in it yet is copied.

// the K or V rows of the device cache in buft, F16 [row_elems, n_rows], created on the first call for that buffer
// type with room for n_tail rows that are not in a block. every device that holds paged layers gets its own cache
// of LLAMA_KV_PAGER_VRAM_SLOTS blocks. nullptr without that setting, when the cache cannot be allocated, or when
// the caches exist with less room for such rows
ggml_tensor * llama_kv_pager_dev_k(llama_kv_pager * pager, ggml_backend_buffer_type_t buft, int64_t n_tail);
ggml_tensor * llama_kv_pager_dev_v(llama_kv_pager * pager, ggml_backend_buffer_type_t buft, int64_t n_tail);

// blocks the device cache holds, 0 without one. a graph whose read may pick more uses the host cache
uint32_t llama_kv_pager_dev_slots(const llama_kv_pager * pager);

// where the rows that are not in a block go: copy them to rows [first, first + n_tail) of both tensors before
// the attention that uses the row list below
int64_t llama_kv_pager_dev_tail_first(const llama_kv_pager * pager);

// brings the blocks that the tokens of a ubatch picked into the device cache that dev_k belongs to and says where
// they are. only
// this small list crosses between the device and the host
// first: I32 [n_picks, n_il*n_tokens], the first cell of each token's picks. one call can cover n_il paged layers
//        that share their cells, such as the head groups of a layer: column c is of layer il + c % n_il
// live:  F32 of the same shape, zero for a pick to skip
// after: optional, the result of llama_kv_pager_build_put of this graph
// verify_k, verify_v: optional F32 [row_elems, block_cells*n_picks*n_il*n_tokens], the picks' rows to compare with
// returns F32 of the shape of first: the device cache row of each pick's first cell, its other cells follow. 0 for
// a skipped pick. the graph makes the row lists for ggml_flash_attn_ext_rows from it
// one call may not pick more distinct blocks than the device cache holds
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
        int              n_il = 1);

// resident blocks
//
// The read above stops the device in every layer: the picks go to the host, which answers where their blocks
// are. A graph whose blocks are all in the device cache before it runs needs no such stop: the host says where
// every block is in an input of the graph, and the layers look their picks up in it on the device.

// false with LLAMA_KV_PAGER_RESIDENT=0
bool llama_kv_pager_dev_resident_enabled(const llama_kv_pager * pager);

// starts the resident read of one graph. the calls below that follow it are one read: together they may not ask
// for more blocks of one device cache than it holds
void llama_kv_pager_dev_resident_begin(llama_kv_pager * pager);

// brings blocks into the device cache that dev_k belongs to, for the n_il paged layers from il on, and says where
// they are. call it before the graph runs, not from the graph
// first: n first cells, the same for every layer. negative for no block
// rows:  out, [n, n_il]: the device cache row of each block's first cell, its other cells follow. 0 for no block
// the blocks have to be in the store: a graph that stores a block and reads it takes llama_kv_pager_build_slots_dev
void llama_kv_pager_dev_resident(
        llama_kv_pager * pager,
        ggml_tensor    * dev_k,
        const int32_t  * first,
        int64_t          n,
        int              il,
        int              n_il,
        float          * rows);
