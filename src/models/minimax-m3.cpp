#include "models.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-pager.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>
#include <cstdint>

// MiniMax-M3: MiniMax-M2 style GQA (per-head QK-norm, partial rotary) with
// DeepSeek-V3 leading-dense + routed/shared experts (sigmoid gating, routed scaling),
// swigluoai activation, and MiniMax Sparse Attention (MSA). MTP is not in released model weights.
// MSA blocks are defined over token positions. The graph translates between position space (block
// selection) and cell space (K/V/indexer storage) via per-ubatch pos<->cell maps populated from llama_kv_cells

void llama_model_minimax_m3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,    hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,    hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,         hparams.indexer_top_k);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,    hparams.indexer_block_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS,  hparams.indexer_local_blocks);

    // BC for MiniMax-M3 GGUFs without indexer_types metadata: leading dense layers have no indexer
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_indexer_full_impl[il] = il >= hparams.n_layer_dense_lead;
    }
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false)) {
        // some MiniMax-M3.1 GGUFs were written without the key although every layer has an indexer: a layer whose
        // indexer weights are in the file attends sparsely
        uint32_t n_found = 0;
        for (uint32_t il = 0; il < hparams.n_layer_dense_lead && il < hparams.n_layer(); ++il) {
            const std::string name = LLM_TN(arch)(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il).str();
            if (ml.get_tensor_meta(name.c_str()) != nullptr) {
                hparams.is_indexer_full_impl[il] = 1;
                n_found++;
            }
        }
        if (n_found > 0) {
            LLAMA_LOG_WARN("%s: the file has no indexer types, but indexer weights in %u of its %u leading dense layers: these layers attend sparsely\n",
                    __func__, n_found, hparams.n_layer_dense_lead);
        }
    }

    msa_p = {
        /*.blk          =*/ (int) hparams.indexer_block_size,
        /*.topk_blocks  =*/ (int) hparams.indexer_top_k,
        /*.local        =*/ (int) hparams.indexer_local_blocks,
    };

    GGML_ASSERT(hparams.indexer_block_size > 0); // avoid div by zero

    switch (hparams.n_layer()) {
        case 60: type = LLM_TYPE_428B_A23B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_minimax_m3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_ff_exp        = hparams.n_ff_exp();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        // per-head QK-norm: a single head_dim vector applied to every head
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < (int) hparams.n_layer_dense_lead) {
            // leading dense layers
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        } else {
            // routed experts
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd, n_ff_exp, n_expert}, 0);

            // shared expert
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        n_ff_exp * n_expert_shared, n_embd}, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
        }

        if (hparams.is_indexer_full(i)) {
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", i), {n_embd, hparams.indexer_n_head * hparams.indexer_head_size}, 0);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", i), {n_embd, hparams.indexer_head_size}, 0);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", i), {hparams.indexer_head_size}, 0);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {hparams.indexer_head_size}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_minimax_m3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// a ubatch of one token per stream selects its blocks in one pass over the indexer keys and gathers their rows
// (decode). so do the few tokens of one paged stream, such as a sampled token and its drafts: every indexer head of
// every token is then a column of one product, up to MSA_DECODE_COLS of them, which is 4 tokens of MiniMax-M3. a
// larger ubatch is a part of a prompt and takes the batch path, which needs no mask per position and token
static const int64_t MSA_DECODE_COLS = 16;
static bool msa_is_decode(int64_t n_tps, int64_t ns, bool paged, int64_t n_idx_head) {
    return n_tps == 1 || (paged && ns == 1 && n_tps*n_idx_head <= MSA_DECODE_COLS);
}

class llm_graph_input_msa : public llm_graph_input_i {
public:
    llm_graph_input_msa(const llama_kv_cache_msa_context * mctx, int blk, int local) :
        mctx(mctx), blk(blk), local(local) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (pos_slot_i && !idx_in_place) { mctx->set_input_pos_slot(pos_slot_i, ubatch); }
        if (pos_slot_f) { mctx->set_input_pos_slot(pos_slot_f, ubatch); }
        if (cell_blk)   { mctx->set_input_cell_pos(cell_blk, ubatch, blk); }
        if (pos_mask)   { mctx->set_input_pos_mask(pos_mask, ubatch); }
        if (paging) { set_input_page(ubatch); }

        // local-force bias over position blocks
        if (bias && ubatch->pos) {
            const int64_t n_tokens = ubatch->n_tokens;
            const int64_t nblk     = bias->ne[0];
            std::vector<float> data((size_t) nblk * n_tokens, 0.0f);
            // without pos_mask the bias also hides the blocks that a token sees no position of: the later ones
            // and the empty ones. a token's own block needs no mask per position, as it is forced below
            if (sel_blk) {
                const std::vector<int32_t> map = mctx->get_pos_cells(ubatch, nblk*blk);
                std::vector<bool> any(nblk, false);
                for (int64_t p = 0; p < nblk*blk; ++p) {
                    any[p/blk] = any[p/blk] || map[p] >= 0;
                }
                for (int64_t i = 0; i < n_tokens; ++i) {
                    const int64_t L = ubatch->pos[i] / blk;
                    for (int64_t b = 0; b < nblk; ++b) {
                        if (b > L || !any[b]) {
                            data[(size_t) i * nblk + b] = -INFINITY;
                        }
                    }
                }
            }
            for (int64_t i = 0; i < n_tokens; ++i) {
                const int64_t L = ubatch->pos[i] / blk;
                for (int l = 0; l < local && L - l >= 0; ++l) {
                    if (L - l < nblk && data[(size_t) i * nblk + (L - l)] == 0.0f) {
                        data[(size_t) i * nblk + (L - l)] = 1e30f;
                    }
                }
            }
            ggml_backend_tensor_set(bias, data.data(), 0, data.size() * sizeof(float));
        }
    }

    // blocks a graph can store at most: the ones that the ubatch completes, and a few that an earlier graph could not
    static int64_t page_n_fresh(int64_t n_tokens, int blk) {
        return page_n_own(n_tokens, blk) + 4;
    }

    // blocks that hold the positions of n_tokens consecutive tokens, at most
    static int64_t page_n_own(int64_t n_tokens, int blk) {
        return (n_tokens + blk - 2)/blk + 1;
    }

    // a ubatch can attend through the K/V pager once every block before its last one is whole and is either in
    // the pager or completed by the ubatch itself. a block with a hole cannot be stored, and one that an earlier
    // graph could not store is not there yet: both keep the graph on the K/V cache
    static bool page_ready(const llama_kv_cache_msa_context * mctx, const llama_ubatch * ubatch, int blk, int64_t n_ps) {
        if (ubatch->n_tokens == 0 || ubatch->pos == nullptr) {
            return false;
        }
        const int64_t nblk = n_ps/blk;
        std::vector<bool> own(nblk, false);
        int64_t n_own = 0;
        int64_t L_max = 0;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const int64_t b = ubatch->pos[i]/blk;
            if (ubatch->pos[i] < 0 || b >= nblk) {
                return false;
            }
            n_own += own[b] ? 0 : 1;
            own[b] = true;
            L_max  = std::max(L_max, b);
        }
        if (n_own > page_n_own(ubatch->n_tokens, blk)) {
            return false;
        }
        const std::vector<int32_t> map    = mctx->get_pos_cells(ubatch, n_ps);
        const std::vector<bool> &  stored = mctx->page_stored();
        for (int64_t b = 0; b < L_max; ++b) {
            int n_cells = 0;
            for (int t = 0; t < blk; ++t) {
                n_cells += map[b*blk + t] >= 0 ? 1 : 0;
            }
            if (n_cells != 0 && (n_cells != blk || !(own[b] || (b < (int64_t) stored.size() && stored[b])))) {
                return false;
            }
        }
        return true;
    }

    // how many blocks the graph of a ubatch stores: the ones the ubatch completes, and whole ones that an earlier
    // graph could not store. most single tokens complete none, and their graphs then leave the store alone
    static int64_t page_n_put(const llama_kv_cache_msa_context * mctx, const llama_ubatch * ubatch, int blk, int64_t n_ps) {
        const int64_t n_max = page_n_fresh(ubatch->n_tokens, blk);
        if (ubatch->n_tokens == 0 || ubatch->pos == nullptr) {
            return n_max;
        }
        int64_t n_put = 0;
        const int64_t nblk       = n_ps/blk;
        const int32_t n_ring     = (int32_t) mctx->get_base()->get_n_ring();
        const int32_t ring_first = (int32_t) mctx->get_base()->get_ring_first();
        const std::vector<int32_t> map    = mctx->get_pos_cells(ubatch, n_ps);
        const std::vector<bool> &  stored = mctx->page_stored();
        std::vector<bool> own(nblk, false);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (ubatch->pos[i] >= 0 && ubatch->pos[i]/blk < nblk) {
                own[ubatch->pos[i]/blk] = true;
            }
        }
        for (int64_t b = 0; b < nblk; ++b) {
            if (!own[b] && ((b < (int64_t) stored.size() && stored[b]) || (n_ring > 0 && map[b*blk] < ring_first))) {
                continue;
            }
            bool full = true;
            for (int t = 0; t < blk && full; ++t) {
                full = map[b*blk + t] >= 0;
            }
            if (full) {
                n_put++;
            }
        }
        return std::min(n_put, n_max);
    }

    // which blocks the K/V pager stores with this ubatch and, for a paged ubatch, which ones its tokens read
    void set_input_page(const llama_ubatch * ubatch) {
        GGML_ASSERT((page_fresh_cells ? page_fresh_cells->ne[0]/blk : 0) == page_n_put(mctx, ubatch, blk, pos_slot_i->ne[0]));
        for (ggml_tensor * t : { page_fresh_cells, page_fresh_rows, page_blk_live, page_tail_rows, page_tail_idx, page_tail_live, page_ring_idxs, page_tail_devrow, page_res_rows }) {
            GGML_ASSERT(t == nullptr || ggml_backend_buffer_is_host(t->buffer));
        }
        const int64_t n_ps = pos_slot_i->ne[0];
        const int64_t nblk = n_ps/blk;
        const std::vector<int32_t> map = mctx->get_pos_cells(ubatch, n_ps);

        // with a window the cache holds the rows of its newest cells only, cell i in row i % n_ring
        const int32_t n_ring     = (int32_t) mctx->get_base()->get_n_ring();
        const int32_t ring_first = (int32_t) mctx->get_base()->get_ring_first();
        auto in_cache = [&](int64_t b) {
            return n_ring == 0 || map[b*blk] >= ring_first;
        };
        auto row = [&](int32_t cell) {
            GGML_ASSERT(n_ring == 0 || cell >= ring_first);
            return n_ring > 0 ? cell % n_ring : cell;
        };
        if (n_ring > 0) {
            if (!page_ready(mctx, ubatch, blk, n_ps)) {
                GGML_ABORT("LLAMA_KV_PAGER_WINDOW: the K/V pager lacks a block that this batch needs and the K/V cache no longer "
                           "has its rows. With a window, tokens can only be removed from the end of the sequence");
            }
            int64_t * idxs = (int64_t *) page_ring_idxs->data;
            for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                idxs[i] = map[ubatch->pos[i]] % n_ring;
            }
        }
        std::vector<bool> & stored = mctx->page_stored();
        if ((int64_t) stored.size() < nblk) {
            stored.resize(nblk, false);
        }
        auto full = [&](int64_t b) {
            for (int t = 0; t < blk; ++t) {
                if (map[b*blk + t] < 0) {
                    return false;
                }
            }
            return true;
        };

        // the blocks this ubatch writes to change, so they are stored again once they are whole
        std::vector<int64_t> fresh;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const int64_t b = ubatch->pos[i]/blk;
            if (b >= nblk || std::find(fresh.begin(), fresh.end(), b) != fresh.end()) {
                continue;
            }
            stored[b] = false;
            fresh.push_back(b);
        }
        const int64_t n_fresh = page_fresh_cells ? page_fresh_cells->ne[0]/blk : 0;
        std::vector<int64_t> put;
        for (const int64_t b : fresh) {
            if ((int64_t) put.size() < n_fresh && !stored[b] && full(b)) {
                stored[b] = true;
                put.push_back(b);
            }
        }
        // a restored session, or a sequence that was cut, leaves whole blocks that are not stored
        for (int64_t b = 0; b < nblk && (int64_t) put.size() < n_fresh; ++b) {
            if (!stored[b] && full(b) && in_cache(b)) {
                stored[b] = true;
                put.push_back(b);
            }
        }

        // padding repeats cell 0, which the pager skips
        int32_t * cells = page_fresh_cells ? (int32_t *) page_fresh_cells->data : nullptr;
        int32_t * rows  = page_fresh_cells ? (int32_t *) page_fresh_rows->data  : nullptr;
        const int64_t n_rows = n_fresh*blk;
        if (page_fresh_cells) {
            std::fill(cells, cells + n_rows, 0);
            std::fill(rows,  rows  + n_rows*hkv, 0);
        }
        for (size_t i = 0; i < put.size(); ++i) {
            for (int t = 0; t < blk; ++t) {
                const int32_t cell = map[put[i]*blk + t];
                cells[i*blk + t] = cell;
                for (int h = 0; h < hkv; ++h) {
                    rows[h*n_rows + i*blk + t] = row(cell)*hkv + h;
                }
            }
        }

        if (!page_blk_live) {
            return;
        }
        GGML_ASSERT(page_ready(mctx, ubatch, blk, n_ps));

        // a token reads every finished block before its own from the pager
        const int64_t n_tokens = ubatch->n_tokens;
        float * blk_live = (float *) page_blk_live->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t L = ubatch->pos[i]/blk;
            for (int64_t b = 0; b < nblk; ++b) {
                blk_live[i*nblk + b] = b < L && stored[b] && full(b) ? 1.0f : 0.0f;
            }
        }

        // the blocks that the token may pick go to the device caches now, and the graph is told where they are
        if (page_res_rows) {
            GGML_ASSERT(page_fresh_cells == nullptr && page_res_rows->ne[0] == nblk);
            GGML_ASSERT(page_res_rows->ne[1] == (int64_t) page_res_dev.size()*hkv);
            std::vector<int32_t> first(nblk, -1);
            for (int64_t i = 0; i < n_tokens; ++i) {
                for (int64_t b = 0; b < nblk; ++b) {
                    if (blk_live[i*nblk + b] != 0.0f) {
                        first[b] = map[b*blk];
                    }
                }
            }
            float * res_rows = (float *) page_res_rows->data;
            llama_kv_pager_dev_resident_begin(page_res_pager);
            for (size_t pil = 0; pil < page_res_dev.size(); ++pil) {
                llama_kv_pager_dev_resident(page_res_pager, page_res_dev[pil], first.data(), nblk, (int) pil*hkv, hkv, res_rows + pil*hkv*nblk);
            }
        }

        // and its own block from the K/V cache, up to its own position. the tokens share the rows of the
        // blocks that the ubatch writes to, in the order of `fresh`
        const int64_t n_pool = page_tail_rows->ne[0];
        GGML_ASSERT((int64_t) fresh.size()*blk <= n_pool);
        int32_t * tail_rows = (int32_t *) page_tail_rows->data;
        std::fill(tail_rows, tail_rows + n_pool*hkv, 0);
        for (int h = 0; h < hkv; ++h) {
            for (size_t j = 0; j < fresh.size(); ++j) {
                for (int t = 0; t < blk; ++t) {
                    const int32_t cell = map[fresh[j]*blk + t];
                    tail_rows[h*n_pool + j*blk + t] = (cell >= 0 ? row(cell) : 0)*hkv + h;
                }
            }
        }
        int32_t * tail_idx  = page_tail_idx    ? (int32_t *) page_tail_idx->data  : nullptr;
        float *   tail_dev  = page_tail_devrow ? (float *) page_tail_devrow->data : nullptr;
        float *   tail_live = (float *) page_tail_live->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t pos = ubatch->pos[i];
            const int64_t L   = pos/blk;
            const int64_t j   = std::find(fresh.begin(), fresh.end(), L) - fresh.begin();
            for (int t = 0; t < blk; ++t) {
                const int64_t p  = L*blk + t;
                const bool    on = map[p] >= 0 && p <= pos;
                if (tail_idx) {
                    tail_idx[i*blk + t] = on ? (int32_t) (j*blk + t) : -1;
                }
                for (int h = 0; h < hkv && tail_dev; ++h) {
                    tail_dev[(i*hkv + h)*blk + t] = on ? (float) (page_dev_tail + h*n_pool + j*blk + t) : 0.0f;
                }
                tail_live[i*blk + t] = on ? 1.0f : 0.0f;
            }
        }
    }

    // valid as long as the tensor dims still match the new ubatch/cache window and the
    // ubatch is in the same regime (decode graphs have pos_slot_f, batch graphs cell_blk)
    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx_new = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

        this->mctx = mctx_new;

        const int64_t n_ps = GGML_PAD((int64_t) mctx_new->get_n_pos(), blk);
        const int64_t ns   = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;

        // a paged batch translates its picks to cells as decode does
        const bool paged = paging && ns == 1 && (page_ring_idxs || page_ready(mctx_new, &params.ubatch, blk, n_ps));

        const bool decode = params.ubatch.n_tokens % ns == 0 && msa_is_decode(params.ubatch.n_tokens/ns, ns, paged, n_idx_head);

        bool res = true;

        res &= bias->ne[0] * blk == n_ps;
        res &= bias->ne[1]       == params.ubatch.n_tokens;

        res &= pos_slot_i->ne[0] == n_ps;
        res &= pos_slot_i->ne[1] == ns;

        res &= idx_in_place == (decode && ns == 1 && mctx_new->pos_cells_in_order(&params.ubatch, n_ps));

        // a paged batch selects without pos_mask, which only a comparison then needs
        res &= sel_blk == (paged && !decode && sel_blk_ok);
        res &= (pos_mask != nullptr) == (!sel_blk || page_verify);
        if (pos_mask) {
            res &= pos_mask->ne[0] == n_ps;
            res &= pos_mask->ne[1] == params.ubatch.n_tokens;
        }

        res &= (decode || paged) == (pos_slot_f != nullptr);
        res &= (decode || paged) == (cell_blk == nullptr);

        if (pos_slot_f) {
            res &= pos_slot_f->ne[0] == n_ps;
            res &= pos_slot_f->ne[1] == ns;
        }

        if (cell_blk) {
            res &= cell_blk->ne[0] == (int64_t) mctx_new->get_base()->get_n_kv();
            res &= cell_blk->ne[1] == ns;
        }

        if (paging) {
            res &= (page_blk_live != nullptr) == paged;
            res &= (page_fresh_cells ? page_fresh_cells->ne[0]/blk : 0) == page_n_put(mctx_new, &params.ubatch, blk, n_ps);
        }
        if (page_blk_live) {
            res &= page_blk_live->ne[1] == params.ubatch.n_tokens;
        }

        return res;
    }

    ggml_tensor * bias       = nullptr; // F32 [nblk, n_tokens] local-force bias (position blocks)
    ggml_tensor * pos_mask   = nullptr; // F32 [n_ps, n_tokens] 0/-inf visibility, by position. not with sel_blk
    ggml_tensor * pos_slot_i = nullptr; // I32 [n_ps, ns]       pos -> cell (get_rows index). not filled with idx_in_place
    ggml_tensor * pos_slot_f = nullptr; // F32 [n_ps, ns]       pos -> cell (gatherable values, decode and paged)
    ggml_tensor * cell_blk   = nullptr; // I32 [n_kv, ns]       cell -> position block (batch that is not paged)

    // only with a K/V pager, see llama-kv-pager.h. the last four only for a ubatch that attends through it
    ggml_tensor * page_fresh_cells = nullptr; // I32 [blk*n_fresh]      cells of the blocks to store, padding repeats one cell
    ggml_tensor * page_fresh_rows  = nullptr; // I32 [blk*n_fresh, hkv] their K/V cache rows, per head group
    ggml_tensor * page_blk_live    = nullptr; // F32 [nblk, n_tokens]   1 for a block that the token reads from the pager
    ggml_tensor * page_tail_rows   = nullptr; // I32 [blk*n_own, hkv]   K/V cache rows of the blocks the ubatch writes to
    ggml_tensor * page_tail_idx    = nullptr; // I32 [blk, n_tokens]    the token's own block among those rows, -1 for none
    ggml_tensor * page_tail_live   = nullptr; // F32 [blk, n_tokens]    1 for its positions up to the token
    ggml_tensor * page_ring_idxs   = nullptr; // I64 [n_tokens]         with a window, the K/V cache rows the ubatch writes
    ggml_tensor * page_tail_devrow = nullptr; // F32 [blk, hkv*n_tokens] with a device cache, where it holds each tail entry, per group
    int64_t       page_dev_tail    = 0;       // the device cache row of the first tail row
    // only for a graph that finds its blocks without a host operation: a token that stores no block, while the
    // device caches hold every finished block of their layers. see llama_kv_pager_dev_resident
    ggml_tensor * page_res_rows    = nullptr; // F32 [nblk, hkv*n_sparse] the device cache row of each block's first cell, per group of each sparse layer
    llama_kv_pager *           page_res_pager = nullptr;
    std::vector<ggml_tensor *> page_res_dev;  // the K rows of the device cache of each sparse layer
    int  hkv    = 0;
    int  n_idx_head = 0; // indexer heads, for msa_is_decode
    bool paging = false; // the graph has a K/V pager
    // a paged batch selects its blocks without pos_mask, whose size is the context times the ubatch: bias hides
    // the blocks a token cannot see. only where a token's own block is forced and the model has no sliding
    // window attention, which hides positions inside a block
    bool sel_blk     = false;
    bool sel_blk_ok  = false;
    // a token of one stream whose cells are in position order scores the indexer keys where they are. the gather
    // through pos_slot_i would copy the keys of every position, in every sparse layer, for each token
    bool idx_in_place = false;
    bool page_verify = false; // LLAMA_KV_PAGER_VERIFY compares with pos_mask

    const llama_kv_cache_msa_context * mctx;

    int blk;
    int local;
};

// a paged batch scores the positions for at most this many tokens at a time, in at most this many parts
static const int64_t MSA_SEL_TOKENS = 128;
static const int64_t MSA_SEL_PARTS  = 16;
// a paged batch attends with at most this many columns times query heads in one call: half of what a kernel
// launch can take, which is the 512 tokens of the default ubatch for 4 head groups of 16 heads
static const int64_t MSA_ATTN_SLICES = 32768;

// LLAMA_KV_PAGER_VERIFY: the positions that a paged ubatch attends to must be the ones that the K/V cache path
// would: the visible positions of the picked blocks
// src: idx I32 [K, Hd, T], pos_mask F32 [n_ps, T], blk_live F32 [nblk, T], tail_live F32 [blk, T]
static void msa_page_check_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith != 0) {
        return;
    }
    const ggml_tensor * idx_t = dst->src[0];
    const int32_t * idx       = (const int32_t *) idx_t->data;
    const float *   pos_mask  = (const float *) dst->src[1]->data;
    const float *   blk_live  = (const float *) dst->src[2]->data;
    const float *   tail_live = (const float *) dst->src[3]->data;

    const int64_t K    = idx_t->ne[0];
    const int64_t Hd   = idx_t->ne[1];
    const int64_t T    = idx_t->ne[2];
    const int64_t n_ps = dst->src[1]->ne[0];
    const int64_t nblk = dst->src[2]->ne[0];
    const int64_t blk  = dst->src[3]->ne[0];

    for (int64_t i = 0; i < T; ++i) {
        // the token's own block is the last one with a visible position
        int64_t L = -1;
        for (int64_t p = n_ps - 1; p >= 0 && L < 0; --p) {
            if (pos_mask[i*n_ps + p] == 0.0f) {
                L = p/blk;
            }
        }
        for (int64_t h = 0; h < Hd; ++h) {
            bool own = false;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t b = idx[(i*Hd + h)*K + k];
                GGML_ASSERT(b >= 0 && b < nblk);
                own = own || b == L;
                for (int64_t t = 0; t < blk; ++t) {
                    const bool want = pos_mask[i*n_ps + b*blk + t] == 0.0f;
                    const bool have = b == L ? tail_live[i*blk + t] != 0.0f : blk_live[i*nblk + b] != 0.0f;
                    if (want != have) {
                        GGML_ABORT("llama_kv_pager: token %d group %d position %d is %s through the pager", (int) i, (int) h,
                                (int) (b*blk + t), have ? "visible only" : "not visible");
                    }
                }
            }
            // the own block is attended to whether it is picked or not
            if (!own && L >= 0) {
                GGML_ABORT("llama_kv_pager: token %d group %d did not pick its own block", (int) i, (int) h);
            }
        }
    }
    *(float *) dst->data = 0.0f;
}

// One FA call for all GQA groups (and at multi-stream decode, all streams) by mapping them onto the FA sequence dim (ne[3])
ggml_tensor * llama_model_minimax_m3::graph::build_attn_msa_fa(
        ggml_tensor * q_cur,   // [D, HQ, T]
        ggml_tensor * k,       // [D, n_keys, 1, C]
        ggml_tensor * v,       // [D, n_keys, 1, C]
        ggml_tensor * mask,    // [n_keys, R, 1, C] f16, contiguous
        int64_t Gp, float kq_scale, int il) const {

    const int64_t D  = q_cur->ne[0];
    const int64_t HQ = q_cur->ne[1];
    const int64_t T  = q_cur->ne[2];
    const int64_t C  = k->ne[3];
    const int64_t R  = HQ*T/(Gp*C);
    GGML_ASSERT(Gp*C*R == HQ*T);
    GGML_ASSERT(mask->type == GGML_TYPE_F16);

    // [D, HQ, T] -> [D, Gp, C, R] -> [D, R, Gp, C]
    // batch  (C=HKV,   R=T): channel = group
    // decode (C=HKV*ns, R=1): channel = (group, stream), group innermost
    ggml_tensor * q = ggml_reshape_4d(ctx0, q_cur, D, Gp, C, R);
    q = ggml_permute(ctx0, q, 0, 2, 3, 1);

    ggml_tensor * o = ggml_flash_attn_ext(ctx0, q, k, v, mask, kq_scale,
                                          hparams.f_max_alibi_bias, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    cb(o, "msa_fattn", il);

    // [D, Gp, R, C] -> [D, Gp, C, R] -> [n_embd, T]
    o = ggml_permute(ctx0, o, 0, 1, 3, 2);
    if (!ggml_is_contiguous(o)) {
        o = ggml_cont(ctx0, o);   // no-op layout at decode (R == 1), copy at batch
    }
    return ggml_reshape_2d(ctx0, o, D*HQ, T);
}

llama_model_minimax_m3::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const auto & mm = static_cast<const llama_model_minimax_m3 &>(model);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    // partial rotary: head_dim != n_rot, so don't assert n_embd_head == n_rot

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    // ==========================================
    // TODO: avoid such kind of complexity in the model graphs

    // MSA calls ggml_flash_attn_ext directly and assumes the non-transposed V layout that
    // llama.cpp only provides when flash attention is enabled. Block selection is anchored
    // to absolute KV cache slots, which equal positions only for append-only per-stream
    // caches either a single sequence, or multiple sequences with kv_unified == false (each
    // stream then has its own slot space). A unified cache with multiple sequences
    // interleaves slots and would silently break block anchoring so it falls back to dense.
    const bool fa_on       = cparams.flash_attn;
    const bool streams_ok  = cparams.n_seq_max == 1 || !cparams.kv_unified;
    const bool msa_enabled = fa_on && streams_ok;

    auto * inp_attn = build_attn_inp_kv_msa(msa_enabled);

    static bool warned_no_fa = false;
    if (!fa_on && !warned_no_fa) {
        LLAMA_LOG_WARN("%s: flash attention disabled; MSA requires it -> running DENSE attention "
                       "(output may be degraded). Enable flash attention for MSA.\n", __func__);
        warned_no_fa = true;
    }
    static bool warned_unified = false;
    if (fa_on && !streams_ok && !warned_unified) {
        LLAMA_LOG_WARN("%s: unified KV cache with n_seq_max > 1; MSA needs per-sequence streams "
                       "-> running DENSE attention. Output may be degraded. Drop --kv-unified to enable MSA.\n", __func__);
        warned_unified = true;
    }
    // ==========================================

    // hoisted per-graph MSA state (shared by every sparse layer)
    llm_graph_input_msa * msa = nullptr;
    ggml_tensor * msa_kqm = nullptr;
    ggml_tensor * msa_mf  = nullptr;   // F32 copy of the FA mask for the final mask add
    int64_t n_kv = 0, n_ps = 0, nblk = 0, ns = 1, n_tps = 0;
    bool msa_decode = false;           // gather (1 token per stream, or the few tokens of a paged stream) vs mask
    bool msa_paged  = false;           // attend through the K/V pager
    const int     blk = mm.msa_p.blk;
    const int64_t Hd  = hparams.indexer_n_head;   // one indexer head per GQA group

    // MSA through the K/V pager, see llama-kv-pager.h
    llama_kv_pager * pager        = nullptr;
    int64_t          page_hkv     = 0;
    int64_t          page_n_fresh = 0;
    int              page_il      = 0;   // the next sparse layer among the paged layers
    bool             page_dev_ok  = false;   // the pager has a cache in the memory of every device with sparse layers
    int64_t          page_dev_n_tail = 0;
    int64_t          page_dev_n_layers = 0;  // the most sparse layers on one device
    std::vector<ggml_tensor *> page_dev_ks;  // the K rows of the device cache of each sparse layer
    // the sparse layers that follow one another on a device share one copy of the rows of their resident blocks:
    // per sparse layer, the first layer of its run and the layers in it
    std::vector<int64_t> page_res_run_0;
    std::vector<int64_t> page_res_run_n;

    if (msa_enabled) {
        const auto * mctx_msa = static_cast<const llama_kv_cache_msa_context *>(mctx);

        msa_kqm = inp_attn->self_attn_mask.raw;
        n_kv  = msa_kqm->ne[0];
        n_tps = msa_kqm->ne[1];        // tokens per stream
        ns    = msa_kqm->ne[3];        // streams in this ubatch
        GGML_ASSERT(msa_kqm->type == GGML_TYPE_F16 && "MSA requires the FA (f16) mask");
        GGML_ASSERT(n_tps*ns == n_tokens);

        // the position axis covers every position currently in the cache and is padded to whole blocks
        n_ps = GGML_PAD((int64_t) mctx_msa->get_n_pos(), blk);
        nblk = n_ps / blk;

        auto inp = std::make_unique<llm_graph_input_msa>(mctx_msa, blk, mm.msa_p.local);
        inp->n_idx_head = (int) Hd;

        inp->bias = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, nblk, n_tokens);  // stream-grouped tokens
        ggml_set_input(inp->bias);

        inp->pos_slot_i = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_ps, ns);
        ggml_set_input(inp->pos_slot_i);

        // page the K/V blocks when the cache layout allows it: one stream of unrotated F16 rows. a block is the
        // rows of one head group, as each group picks its own blocks
        // the pager's host operations cannot run on tensors that are split across devices
        if (llama_kv_pager_enabled() && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR && cparams.n_seq_max == 1 && ns == 1 && blk > 1) {
            int      il_first = -1;
            uint32_t n_sparse = 0;
            bool     rot      = false;
            for (int il = 0; il < n_layer; ++il) {
                if (hparams.is_indexer_full(il)) {
                    il_first = il_first < 0 ? il : il_first;
                    n_sparse++;
                    rot = rot || inp_attn->self_k_rot[il] || inp_attn->self_v_rot[il];
                }
            }
            if (il_first >= 0 && !rot) {
                const ggml_tensor * k = mctx_msa->get_base()->get_k(ctx0, il_first);
                const ggml_tensor * v = mctx_msa->get_base()->get_v(ctx0, il_first);
                if (k->ne[3] == 1 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && k->ne[0] == v->ne[0]) {
                    page_hkv = k->ne[1];
                    // what a device cache has to hold. one read serves the head groups of a layer: its tokens pick
                    // topk_blocks each, and together no more than the blocks of the context. and a token reads its
                    // picks in every sparse layer of a device, which a smaller cache would fetch again for each token
                    const int64_t nblk_ctx    = (GGML_PAD((int64_t) cparams.n_ctx, 256) + blk - 1)/blk;
                    const int64_t n_pick_tok  = std::min<int64_t>(mm.msa_p.topk_blocks, nblk_ctx)*page_hkv;
                    const int64_t read_blocks = std::min<int64_t>((int64_t) mm.msa_p.topk_blocks*cparams.n_ubatch, nblk_ctx)*page_hkv;
                    std::map<ggml_backend_buffer_type_t, int64_t> n_dev_layers;
                    int64_t n_dev_max = 0;
                    for (int il = 0; il < n_layer; ++il) {
                        if (hparams.is_indexer_full(il)) {
                            const ggml_tensor * kl = mctx_msa->get_base()->get_k(ctx0, il);
                            n_dev_max = std::max(n_dev_max, ++n_dev_layers[ggml_backend_buffer_get_type(kl->view_src->buffer)]);
                        }
                    }
                    const int64_t dev_blocks = std::max(read_blocks, n_pick_tok*n_dev_max);
                    page_dev_n_layers = n_dev_max;
                    pager    = llama_kv_pager_get({(uint32_t) blk, (uint32_t) k->ne[0], n_sparse*(uint32_t) page_hkv, (uint32_t) dev_blocks});
                }
                // attention can read the pager's device cache in place: one cache for each device with sparse layers
                if (pager) {
                    page_dev_n_tail = page_hkv*blk*llm_graph_input_msa::page_n_own(cparams.n_ubatch, blk);
                    page_dev_ok     = true;
                    for (int il = 0; il < n_layer; ++il) {
                        if (hparams.is_indexer_full(il)) {
                            const ggml_tensor * kl = mctx_msa->get_base()->get_k(ctx0, il);
                            page_dev_ks.push_back(llama_kv_pager_dev_k(pager, ggml_backend_buffer_get_type(kl->view_src->buffer), page_dev_n_tail));
                            page_dev_ok = page_dev_ok && page_dev_ks.back() != nullptr;
                        }
                    }
                }
            }
        }
        // with a window nothing but the pager can attend over the sparse layers
        const uint32_t n_ring = mctx_msa->get_base()->get_n_ring();
        if (n_ring > 0 && pager == nullptr) {
            GGML_ABORT("LLAMA_KV_PAGER_WINDOW is set, but the K/V pager did not start: see the error above, or unset the window");
        }
        msa_paged  = pager && (n_ring > 0 || llm_graph_input_msa::page_ready(mctx_msa, &ubatch, blk, n_ps));
        msa_decode = msa_is_decode(n_tps, ns, msa_paged, Hd);
        inp->idx_in_place = msa_decode && ns == 1 && mctx_msa->pos_cells_in_order(&ubatch, n_ps);

        inp->sel_blk_ok  = mm.msa_p.local >= 1 && hparams.swa_type == LLAMA_SWA_TYPE_NONE;
        inp->sel_blk     = msa_paged && !msa_decode && inp->sel_blk_ok;
        inp->page_verify = pager && llama_kv_pager_verify(pager);
        if (!inp->sel_blk || inp->page_verify) {
            inp->pos_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_ps, n_tokens);
            ggml_set_input(inp->pos_mask);
        }

        if (msa_decode || msa_paged) {
            inp->pos_slot_f = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_ps, ns);
            ggml_set_input(inp->pos_slot_f);
        }
        if (!msa_decode && !msa_paged) {
            inp->cell_blk = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, ns);
            ggml_set_input(inp->cell_blk);

            msa_mf = ggml_cast(ctx0, msa_kqm, GGML_TYPE_F32);
        }

        if (pager) {
            inp->paging = true;
            inp->hkv    = (int) page_hkv;
            page_n_fresh = llm_graph_input_msa::page_n_put(mctx_msa, &ubatch, blk, n_ps);
            if (page_n_fresh > 0) {
                inp->page_fresh_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, blk*page_n_fresh);
                inp->page_fresh_rows  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, blk*page_n_fresh, page_hkv);
            }
            if (msa_paged) {
                const int64_t n_own = llm_graph_input_msa::page_n_own(n_tokens, blk);
                inp->page_blk_live  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, nblk, n_tokens);
                inp->page_tail_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, blk*n_own, page_hkv);
                // a read that may pick more blocks than the device cache holds goes through the host cache
                const int64_t n_picked = std::min<int64_t>((int64_t) std::min<int64_t>(mm.msa_p.topk_blocks, nblk)*n_tokens, nblk)*page_hkv;
                if (page_dev_ok && n_picked <= (int64_t) llama_kv_pager_dev_slots(pager)) {
                    inp->page_tail_devrow = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, blk, page_hkv*n_tokens);
                    inp->page_dev_tail    = llama_kv_pager_dev_tail_first(pager);
                } else {
                    inp->page_tail_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, blk, n_tokens);
                }
                inp->page_tail_live = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, blk, n_tokens);
                // a decode graph that stores no block finds its blocks without a host operation, as long as the device
                // caches hold every finished block of their layers. comparing needs the host operation
                const int64_t res_slots = (int64_t) llama_kv_pager_dev_slots(pager);
                const int64_t res_blk   = page_hkv*page_dev_n_layers;   // slots that one position block takes on a device
                const bool    res_ok    = inp->page_tail_devrow && msa_decode && !inp->page_verify && llama_kv_pager_dev_resident_enabled(pager);
                if (res_ok) {
                    static bool said   = false;
                    static bool warned = false;
                    const int64_t nblk_ctx = (GGML_PAD((int64_t) cparams.n_ctx, 256) + blk - 1)/blk;
                    if (!said) {
                        LLAMA_LOG_INFO("%s: K/V pager: single tokens find their blocks without a host read up to %lld tokens of context "
                                "(%lld blocks in each device cache, %lld paged layers on one device)\n", __func__,
                                (long long) (res_slots/res_blk*blk), (long long) res_slots, (long long) page_dev_n_layers);
                        said = true;
                    }
                    if (!warned && nblk*res_blk > res_slots) {
                        LLAMA_LOG_WARN("%s: K/V pager: the context passed %lld tokens, single tokens now stop for a host read in every paged "
                                "layer. LLAMA_KV_PAGER_VRAM_SLOTS=%lld covers a context of %u tokens\n", __func__,
                                (long long) (res_slots/res_blk*blk), (long long) (nblk_ctx*res_blk), cparams.n_ctx);
                        warned = true;
                    }
                }
                if (res_ok && inp->page_fresh_cells == nullptr && nblk*res_blk <= res_slots) {
                    inp->page_res_rows  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, nblk, page_hkv*(int64_t) page_dev_ks.size());
                    inp->page_res_pager = pager;
                    // this graph does not read pos_slot_f, which is filled all the same
                    ggml_build_forward_expand(gf, inp->pos_slot_f);
                    inp->page_res_dev   = page_dev_ks;
                    for (size_t i = 0; i < page_dev_ks.size(); ++i) {
                        const bool run = i > 0 && page_dev_ks[i] == page_dev_ks[i - 1];
                        page_res_run_0.push_back(run ? page_res_run_0.back() : (int64_t) i);
                    }
                    for (size_t i = 0; i < page_dev_ks.size(); ++i) {
                        page_res_run_n.push_back(std::count(page_res_run_0.begin(), page_res_run_0.end(), page_res_run_0[i]));
                    }
                }
            }
            if (n_ring > 0) {
                inp->page_ring_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
            }
            for (ggml_tensor * t : { inp->page_fresh_cells, inp->page_fresh_rows, inp->page_blk_live, inp->page_tail_rows, inp->page_tail_idx, inp->page_tail_live, inp->page_ring_idxs, inp->page_tail_devrow, inp->page_res_rows }) {
                if (t) {
                    ggml_set_input(t);
                    ggml_build_forward_expand(gf, t);
                }
            }
        }

        msa = (llm_graph_input_msa *) res->add_input(std::move(inp));
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // a view of a graph input stays on the host with its input, and the scheduler copies every such view that a
    // device reads. the layers share their views, so that an input goes to a device once and not once per layer
    std::map<std::tuple<const ggml_tensor *, int64_t, int64_t, int64_t, int64_t, size_t>, ggml_tensor *> inp_views;
    // ne0..ne3 elements of t from byte offs on
    auto inp_view = [&](ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t offs = 0) {
        GGML_ASSERT((t->flags & GGML_TENSOR_FLAG_INPUT) && t->view_src == nullptr);
        GGML_ASSERT(offs + ggml_row_size(t->type, ne0*ne1*ne2*ne3) <= ggml_nbytes(t));
        ggml_tensor *& view = inp_views[std::make_tuple(t, ne0, ne1, ne2, ne3, offs)];
        if (view == nullptr) {
            const size_t nb1 = ggml_row_size(t->type, ne0);
            view = ggml_view_4d(ctx0, t, ne0, ne1, ne2, ne3, nb1, nb1*ne1, nb1*ne1*ne2, offs);
        }
        return view;
    };

    const bool extract_last = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // self-attention
        {
            cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // per-head QK RMSNorm (weights already include Gemma's +1)
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            // partial rotary: only the first n_rot dims are rotated
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            const bool is_sparse = msa_enabled && hparams.is_indexer_full(il);

            if (!is_sparse) {
                cur = build_attn(inp_attn, model.layers[il].wo, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                        1.0f/sqrtf(float(n_embd_head)), il);
            } else {
                const int64_t n_idx_dim = hparams.indexer_head_size;   // 128

                // Index Branch, project, norm, partial RoPE, cache
                ggml_tensor * iq = build_lora_mm(model.layers[il].index_q_proj, cur);
                ggml_tensor * ik = build_lora_mm(model.layers[il].index_k_proj, cur);
                iq = ggml_reshape_3d(ctx0, iq, n_idx_dim, Hd, n_tokens);
                ik = ggml_reshape_3d(ctx0, ik, n_idx_dim, 1,  n_tokens);
                iq = build_norm(iq, model.layers[il].index_q_norm, NULL, LLM_NORM_RMS, il);  // +1 baked
                ik = build_norm(ik, model.layers[il].index_k_norm, NULL, LLM_NORM_RMS, il);
                iq = build_rope(iq, inp_pos, il);
                ik = build_rope(ik, inp_pos, il);

                const auto * mctx_msa_l = static_cast<const llama_kv_cache_msa_context *>(mctx);
                const auto * mctx_cur = mctx_msa_l->get_base();
                const auto * mctx_idx = mctx_msa_l->get_idx();
                ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs_idx(), il));
                ggml_tensor * ik_kv = mctx_idx->get_k(ctx0, il);

                if (inp_attn->self_k_rot[il]) {
                    Qcur = llama_mul_mat_hadamard(ctx0, Qcur, inp_attn->self_k_rot[il]);
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
                }
                if (inp_attn->self_v_rot[il]) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
                }

                // Main branch: store K/V, take cache views
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, Vcur);
                // a windowed layer writes to the rows of its ring
                ggml_tensor * ring_idxs = msa->page_ring_idxs;
                ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, ring_idxs ? ring_idxs : inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, ring_idxs ? ring_idxs : inp_attn->get_v_idxs(), il));
                ggml_tensor * k = mctx_cur->get_k(ctx0, il);
                ggml_tensor * v = mctx_cur->get_v(ctx0, il);
                GGML_ASSERT(!(v->nb[1] > v->nb[2]) && "MSA assumes v_trans=false (FA on)");

                const int64_t D   = k->ne[0];
                const int64_t HKV = k->ne[1];
                const int64_t Gp  = n_head/HKV;
                GGML_ASSERT(HKV == Hd && "MSA: one indexer head per GQA group");
                GGML_ASSERT(k->ne[3] == ns);
                const int K = mm.msa_p.topk_blocks < (int) nblk ? mm.msa_p.topk_blocks : (int) nblk;

                const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

                // one row per cell and head group: [D, HKV*n_kv]
                ggml_tensor * k2 = nullptr;
                ggml_tensor * v2 = nullptr;
                ggml_tensor * stored = nullptr;
                const int pil = page_il;
                if (pager) {
                    page_il++;
                    GGML_ASSERT(HKV == page_hkv);
                    k2 = ggml_view_2d(ctx0, k, D, HKV*k->ne[2], k->nb[1], 0);
                    v2 = ggml_view_2d(ctx0, v, D, HKV*v->ne[2], v->nb[1], 0);
                    // every whole block that this ubatch wrote to goes to the store, after its rows reach the cache:
                    // the rows of all head groups in one write, in the store's type. a paged read takes the write
                    // as an input, so that both run in one stop on the host
                    if (msa->page_fresh_cells) {
                        ggml_tensor * rows = inp_view(msa->page_fresh_rows, blk*page_n_fresh*HKV, 1, 1, 1);
                        stored = llama_kv_pager_build_put(ctx0, pager,
                                ggml_cast(ctx0, ggml_get_rows(ctx0, k2, rows), GGML_TYPE_F16),
                                ggml_cast(ctx0, ggml_get_rows(ctx0, v2, rows), GGML_TYPE_F16), msa->page_fresh_cells, pil*(int) HKV, (int) HKV);
                        if (!msa_paged) {
                            ggml_build_forward_expand(gf, stored);
                        }
                    }
                }

                // the finished blocks come from the pager, each group reads the blocks its tokens picked. a token's
                // own block, which the indexer always picks, is still in the cache
                // idx: I32 [K, Hd, n_tokens], the position blocks that each group picked for each token
                auto attn_paged = [&](ggml_tensor * idx) {
                    const int64_t T      = n_tokens;
                    const int64_t n_pick = (int64_t) blk*K;
                    const int64_t n_all  = GGML_PAD(n_pick + blk, 256); // flash attention takes whole strides of keys
                    const int64_t n_pad  = n_all - n_pick - blk;
                    const int64_t n_pool = msa->page_tail_rows->ne[0];
                    // a windowed cache no longer has most of the rows to compare with
                    const bool    verify = llama_kv_pager_verify(pager) && msa->page_ring_idxs == nullptr;
                    // a token's picks are distinct blocks, and no token picks more blocks than there are
                    const int64_t n_blocks_max = std::min<int64_t>((int64_t) K*T, nblk);

                    if (llama_kv_pager_verify(pager)) {
                        ggml_tensor * args[] = { idx, msa->pos_mask, msa->page_blk_live, msa->page_tail_live };
                        ggml_build_forward_expand(gf, ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, msa_page_check_op, 1, nullptr));
                    }

                    ggml_tensor * idx_n = ggml_cast(ctx0, idx, GGML_TYPE_F32);
                    ggml_tensor * idx_f = ggml_scale(ctx0, idx_n, (float) blk);
                    // a read that may pick more blocks than the device cache holds goes through the host cache
                    const bool page_dev_use = msa->page_tail_devrow != nullptr;

                    // the cells of the picks' positions: [n_pick, Hd, T]. with a device cache only to compare
                    ggml_tensor * cs = nullptr;
                    if (!page_dev_use || verify) {
                        ggml_tensor * tj = ggml_add(ctx0,
                                ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, idx_f, 1, K*Hd*T), blk, K*Hd*T, 1, 1),
                                ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) blk, 1.0f), blk, 1));
                        cs = ggml_get_rows(ctx0,
                                inp_view(msa->pos_slot_f, 1, n_ps, 1, 1),
                                ggml_cast(ctx0, ggml_reshape_2d(ctx0, tj, n_pick*Hd*T, 1), GGML_TYPE_I32));
                        cs = ggml_reshape_3d(ctx0, cs, n_pick, Hd, T);
                    }

                    // whether each token reads each of its picks: [K, Hd, T], and per cell [n_pick, Hd, T]
                    ggml_tensor * lv1 = ggml_get_rows(ctx0,
                            inp_view(msa->page_blk_live, 1, nblk, T, 1),
                            ggml_reshape_2d(ctx0, idx, K*Hd, T));
                    ggml_tensor * lv = ggml_reshape_3d(ctx0, ggml_repeat_4d(ctx0, lv1, blk, K*Hd, T, 1), n_pick, Hd, T);
                    lv1 = ggml_reshape_3d(ctx0, lv1, K, Hd, T);

                    // the first cell of each pick: [K, Hd, T]
                    ggml_tensor * first = nullptr;
                    if (page_dev_use && msa->page_res_rows == nullptr) {
                        first = ggml_get_rows(ctx0,
                                inp_view(msa->pos_slot_f, 1, n_ps, 1, 1),
                                ggml_cast(ctx0, ggml_reshape_2d(ctx0, idx_f, K*Hd*T, 1), GGML_TYPE_I32));
                        first = ggml_reshape_3d(ctx0, first, K, Hd, T);
                    }

                    if (page_dev_use) {
                        // the picked blocks stay in the pager's device cache, and one read serves all groups: only
                        // where each block is crosses from the host. C = Hd*T columns, one per token and group
                        const int64_t C      = Hd*T;
                        ggml_backend_buffer_type_t dev_buft = ggml_backend_buffer_get_type(k->view_src->buffer);
                        ggml_tensor * page_dev_k = llama_kv_pager_dev_k(pager, dev_buft, page_dev_n_tail);
                        ggml_tensor * page_dev_v = llama_kv_pager_dev_v(pager, dev_buft, page_dev_n_tail);
                        const size_t  nb_row = page_dev_k->nb[1];
                        const size_t  tail_0 = (size_t) llama_kv_pager_dev_tail_first(pager)*nb_row;

                        // the rows of the tokens' own blocks go next to the cached blocks, group after group
                        ggml_tensor * tail_rows = inp_view(msa->page_tail_rows, n_pool*HKV, 1, 1, 1);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_get_rows(ctx0, k2, tail_rows),
                                    ggml_view_2d(ctx0, page_dev_k, D, n_pool*HKV, nb_row, tail_0)));
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_get_rows(ctx0, v2, tail_rows),
                                    ggml_view_2d(ctx0, page_dev_v, D, n_pool*HKV, nb_row, tail_0)));

                        // comparing takes a copy of every picked row from the K/V cache
                        ggml_tensor * pick_rows = !verify ? nullptr : ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0,
                                        ggml_scale(ctx0, cs, (float) HKV),
                                        ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) HKV, 1.0f), 1, Hd, 1)), n_pick*C), GGML_TYPE_I32);

                        // where each pick's block is in the device cache: [K, C]
                        ggml_tensor * at = nullptr;
                        if (msa->page_res_rows) {
                            // every block is there, and an input lists their rows by position block, for each group
                            // of each sparse layer: the picks look them up on the device
                            const int64_t run_0 = page_res_run_0[pil];
                            const float   off   = (float) ((pil - run_0)*HKV*nblk);
                            ggml_tensor * sel = ggml_add(ctx0, idx_n,
                                    ggml_reshape_3d(ctx0, ggml_arange(ctx0, off, off + (float) (HKV*nblk), (float) nblk), 1, Hd, 1));
                            at = ggml_get_rows(ctx0,
                                    inp_view(msa->page_res_rows, 1, nblk*HKV*page_res_run_n[pil], 1, 1, (size_t) (run_0*HKV*nblk)*sizeof(float)),
                                    ggml_cast(ctx0, ggml_reshape_2d(ctx0, sel, K*C, 1), GGML_TYPE_I32));
                        } else {
                            at = llama_kv_pager_build_slots_dev(ctx0, pager, page_dev_k,
                                    ggml_cast(ctx0, ggml_reshape_2d(ctx0, first, K, C), GGML_TYPE_I32), ggml_reshape_2d(ctx0, lv1, K, C),
                                    stored,
                                    verify ? ggml_get_rows(ctx0, k2, pick_rows) : nullptr,
                                    verify ? ggml_get_rows(ctx0, v2, pick_rows) : nullptr, pil*(int) HKV, (int) HKV);
                        }

                        // per column: its picks, its own block, then padding. a pick's cells follow its first. a
                        // skipped pick and padding read row 0 under a -inf mask
                        ggml_tensor * pad  = n_pad > 0 ? ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pad, C), 0.0f) : nullptr;
                        ggml_tensor * rows = ggml_add(ctx0,
                                ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, at, 1, K*C), blk, K*C, 1, 1),
                                ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) blk, 1.0f), blk, 1));
                        rows = ggml_concat(ctx0, ggml_reshape_2d(ctx0, rows, n_pick, C), msa->page_tail_devrow, 0);
                        ggml_tensor * live = ggml_concat(ctx0, ggml_reshape_2d(ctx0, lv, n_pick, C),
                                ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, inp_view(msa->page_tail_live, blk, 1, T, 1), blk, Hd, T, 1), blk, C), 0);
                        if (pad) {
                            rows = ggml_concat(ctx0, rows, pad, 0);
                            live = ggml_concat(ctx0, live, pad, 0);
                        }
                        rows = ggml_cast(ctx0, rows, GGML_TYPE_I32);

                        // log maps 1 to 0 and 0 to -inf
                        ggml_tensor * mask = ggml_cast(ctx0, ggml_log(ctx0, live), GGML_TYPE_F16);
                        mask = ggml_reshape_4d(ctx0, mask, n_all, 1, 1, C);
                        cb(mask, "kq_mask_msa_paged", il);

                        const size_t  nb_head = ggml_row_size(page_dev_k->type, D);
                        ggml_tensor * k_sel   = ggml_view_3d(ctx0, page_dev_k, D, 1, page_dev_k->ne[1], nb_head, nb_row, 0);
                        ggml_tensor * v_sel   = ggml_view_3d(ctx0, page_dev_v, D, 1, page_dev_v->ne[1], nb_head, nb_row, 0);

                        // the query heads of a group are adjacent, so a column is the Gp heads of one group and token
                        ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_is_contiguous(Qcur) ? Qcur : ggml_cont(ctx0, Qcur), D, Gp, C);
                        // a kernel launch takes at most 65535 slices, and the vector kernel makes one per column and
                        // query head: a large ubatch attends in several calls
                        const int64_t n_cols = std::max<int64_t>(1, MSA_ATTN_SLICES/Gp/Hd)*Hd;
                        ggml_tensor * out = nullptr;
                        for (int64_t c0 = 0; c0 < C; c0 += n_cols) {
                            const int64_t n = std::min(n_cols, C - c0);
                            ggml_tensor * q_p    = n == C ? q    : ggml_view_3d(ctx0, q, D, Gp, n, q->nb[1], q->nb[2], c0*q->nb[2]);
                            ggml_tensor * mask_p = n == C ? mask : ggml_view_4d(ctx0, mask, n_all, 1, 1, n, mask->nb[1], mask->nb[2], mask->nb[3], c0*mask->nb[3]);
                            ggml_tensor * rows_p = n == C ? rows : ggml_view_2d(ctx0, rows, n_all, n, rows->nb[1], c0*rows->nb[1]);
                            ggml_tensor * o = build_attn_mha(q_p, k_sel, v_sel, mask_p, rows_p, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
                            o   = ggml_reshape_2d(ctx0, ggml_is_contiguous(o) ? o : ggml_cont(ctx0, o), D*Gp, n);
                            out = out ? ggml_concat(ctx0, out, o, 1) : o;
                        }
                        return ggml_reshape_2d(ctx0, out, D*Gp*Hd, T);
                    }

                    ggml_tensor * out = nullptr;
                    for (int64_t h = 0; h < HKV; ++h) {
                        const int pl = pil*(int) HKV + (int) h;

                        // the part of group h: [n, Hd, T] -> [n, T]
                        auto of_group = [&](ggml_tensor * t) {
                            return ggml_reshape_2d(ctx0,
                                    ggml_cont(ctx0, ggml_view_3d(ctx0, t, t->ne[0], 1, T, t->nb[1], t->nb[2], h*t->nb[1])), t->ne[0], T);
                        };
                        ggml_tensor * cells_f = cs ? of_group(cs) : nullptr;
                        ggml_tensor * live_h  = of_group(lv);

                        ggml_tensor * tail_rows = inp_view(msa->page_tail_rows, n_pool, 1, 1, 1, h*n_pool*sizeof(int32_t));
                        // comparing takes a copy of every picked row from the K/V cache
                        ggml_tensor * pick_rows = !verify ? nullptr : ggml_cast(ctx0,
                                ggml_reshape_1d(ctx0, ggml_scale_bias(ctx0, cells_f, (float) HKV, (float) h), n_pick*T), GGML_TYPE_I32);

                        ggml_tensor * tail_k  = ggml_get_rows(ctx0, k2, tail_rows);
                        ggml_tensor * tail_v  = ggml_get_rows(ctx0, v2, tail_rows);
                        ggml_tensor * ver_k   = verify ? ggml_get_rows(ctx0, k2, pick_rows) : nullptr;
                        ggml_tensor * ver_v   = verify ? ggml_get_rows(ctx0, v2, pick_rows) : nullptr;

                        // per token: its picks, its own block, then padding
                        ggml_tensor * pad  = n_pad > 0 ? ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pad, T), 0.0f) : nullptr;
                        ggml_tensor * live = ggml_concat(ctx0, live_h, msa->page_tail_live, 0);
                        if (pad) {
                            live = ggml_concat(ctx0, live, pad, 0);
                        }

                        ggml_tensor * kv   = nullptr; // K rows, then V rows
                        ggml_tensor * rows = nullptr;
                        size_t        nb_v = 0;       // where the V rows start
                        ggml_tensor * cells_h = ggml_cast(ctx0, cells_f, GGML_TYPE_I32);
                        kv   = llama_kv_pager_build_get(ctx0, pager, cells_h, live_h, stored ? stored : cells_h,
                                tail_k, tail_v, n_blocks_max, ver_k, ver_v, pl);
                        rows = llama_kv_pager_build_rows(ctx0, pager, kv, live, pl, msa->page_tail_idx);
                        nb_v = kv->nb[2];

                        // log maps 1 to 0 and 0 to -inf
                        ggml_tensor * mask = ggml_cast(ctx0, ggml_log(ctx0, live), GGML_TYPE_F16);
                        mask = ggml_reshape_4d(ctx0, mask, n_all, 1, 1, T);
                        cb(mask, "kq_mask_msa_paged", il);

                        const size_t  nb_head = ggml_row_size(kv->type, D);
                        ggml_tensor * k_sel   = ggml_view_3d(ctx0, kv, D, 1, kv->ne[1], nb_head, kv->nb[1], 0);
                        ggml_tensor * v_sel   = ggml_view_3d(ctx0, kv, D, 1, kv->ne[1], nb_head, kv->nb[1], nb_v);

                        // the query heads of this group, one query per row list
                        ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur, D, Gp, T, Qcur->nb[1], Qcur->nb[2], h*Gp*Qcur->nb[1]);
                        ggml_tensor * o_h = build_attn_mha(q_h, k_sel, v_sel, mask, rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);

                        out = out ? ggml_concat(ctx0, out, o_h, 0) : o_h;
                    }
                    return out;
                };

                if (msa_decode) {
                    // decode: batched over streams top-k + gather, one grouped FA
                    // the indexer keys by position: gathered through the pos -> cell map, or the rows of the cache
                    // themselves where a cell holds the position of its number. the rows past the last position are
                    // then old keys or zeros, which pos_mask hides like the unmapped positions of the gather
                    ggml_tensor * ik3 = ggml_view_3d(ctx0, ik_kv, n_idx_dim, msa->idx_in_place ? n_ps : n_kv, ns,
                            ik_kv->nb[2], ik_kv->nb[3], 0);
                    ggml_tensor * ikp = msa->idx_in_place ? ik3 : ggml_get_rows(ctx0, ik3, msa->pos_slot_i);   // [n_idx_dim, n_ps, ns]
                    // the tokens of the one stream share its keys, so the indexer heads of all of them are the columns
                    // of one product: [n_ps, Hd, n_tokens]. several streams give one token each: [n_ps, Hd, 1, ns]
                    const bool one = ns == 1;
                    ggml_tensor * iqc = one ? ggml_reshape_2d(ctx0, iq, n_idx_dim, Hd*n_tokens) : ggml_reshape_4d(ctx0, iq, n_idx_dim, Hd, 1, ns);
                    ggml_tensor * sc  = ggml_mul_mat(ctx0,
                            ggml_reshape_4d(ctx0, ikp, n_idx_dim, n_ps, 1, ns), iqc);
                    // the reference computes the indexer scores in F32: https://github.com/huggingface/transformers/blob/0f53828e83f2212060233d2ea552cc76617b8712/src/transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py#L562
                    ggml_prec_set_acc(sc, GGML_PREC_F32);
                    if (one) {
                        sc = ggml_reshape_3d(ctx0, sc, n_ps, Hd, n_tokens);
                    }
                    // unmapped positions come out -inf, so they can never rank into the top-k
                    sc = ggml_add(ctx0, sc,
                            one ? inp_view(msa->pos_mask, n_ps, 1, n_tokens, 1) : inp_view(msa->pos_mask, n_ps, 1, 1, ns));
                    ggml_tensor * bs = ggml_pool_2d(ctx0, sc, GGML_OP_POOL_MAX, blk, 1, blk, 1, 0, 0);
                    cb(bs, "msa_bs", il);

                    ggml_tensor * bsf = ggml_add(ctx0, bs,
                            one ? inp_view(msa->bias, nblk, 1, n_tokens, 1) : inp_view(msa->bias, nblk, 1, 1, ns));
                    ggml_tensor * idx = ggml_top_k(ctx0, bsf, K);   // position blocks

                    if (msa_paged) {
                        cur = attn_paged(ggml_reshape_3d(ctx0, idx, K, Hd, n_tokens));
                    } else {
                    // pos idx:  tj[t,k,h,s] = blk*idx[k,h,s] + t   (positions - mask gather)
                    // cell idx: cs[t,k,h,s] = pos_slot[tj]         (pos -> cell translation)
                    // row idx:  tr[t,k,h,s] = cs*HKV + h           (per-stream K/V gather)
                    ggml_tensor * a = ggml_scale(ctx0, ggml_cast(ctx0, idx, GGML_TYPE_F32), (float) blk);
                    a = ggml_reshape_4d(ctx0, a, 1, K, Hd, ns);
                    ggml_tensor * tj = ggml_add(ctx0,
                            ggml_repeat_4d(ctx0, a, blk, K, Hd, ns),
                            ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) blk, 1.0f), blk, 1, 1));

                    ggml_tensor * tokj = ggml_cast(ctx0, ggml_reshape_2d(ctx0, tj, (int64_t) blk*K*Hd, ns), GGML_TYPE_I32);

                    ggml_tensor * cs = ggml_get_rows(ctx0,
                            inp_view(msa->pos_slot_f, 1, n_ps, ns, 1), tokj);   // [1, blk*K*Hd, ns]
                    cs = ggml_reshape_4d(ctx0, cs, blk, K, Hd, ns);

                    ggml_tensor * tr = ggml_add(ctx0,
                            ggml_scale(ctx0, cs, (float) HKV),
                            ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) HKV, 1.0f), 1, 1, Hd));

                    ggml_tensor * tokr = ggml_cast(ctx0, ggml_reshape_2d(ctx0, tr, (int64_t) blk*K*Hd, ns), GGML_TYPE_I32);

                    ggml_tensor * k3 = ggml_view_3d(ctx0, k, D, HKV*n_kv, ns, k->nb[1], k->nb[3], 0);
                    ggml_tensor * v3 = ggml_view_3d(ctx0, v, D, HKV*n_kv, ns, v->nb[1], v->nb[3], 0);
                    ggml_tensor * mp = inp_view(msa->pos_mask, 1, n_ps, ns, 1);

                    ggml_tensor * kg = ggml_get_rows(ctx0, k3, tokr);
                    ggml_tensor * vg = ggml_get_rows(ctx0, v3, tokr);
                    ggml_tensor * mg = ggml_get_rows(ctx0, mp, tokj);

                    // fold (group, stream) onto the FA channel dim
                    const ggml_type kt = ggml_is_quantized(k->type) ? GGML_TYPE_F16 : k->type;
                    const ggml_type vt = ggml_is_quantized(v->type) ? GGML_TYPE_F16 : v->type;
                    ggml_tensor * kfa = ggml_reshape_4d(ctx0, kg, D, (int64_t) blk*K, 1, Hd*ns);
                    ggml_tensor * vfa = ggml_reshape_4d(ctx0, vg, D, (int64_t) blk*K, 1, Hd*ns);
                    if (kfa->type != kt) { kfa = ggml_cast(ctx0, kfa, kt); }
                    if (vfa->type != vt) { vfa = ggml_cast(ctx0, vfa, vt); }
                    // the FA mask must be F16
                    ggml_tensor * mfa = ggml_cast(ctx0, ggml_reshape_4d(ctx0, mg, (int64_t) blk*K, 1, 1, Hd*ns), GGML_TYPE_F16);

                    cur = build_attn_msa_fa(Qcur, kfa, vfa, mfa, Gp, kq_scale, il);
                    }
                } else {
                    // batch: per-stream loop
                    std::vector<ggml_tensor *> outs(ns);
                    for (int64_t st = 0; st < ns; ++st) {
                        ggml_tensor * iq_s = ggml_view_3d(ctx0, iq, n_idx_dim, Hd, n_tps,
                                iq->nb[1], iq->nb[2], st*n_tps*iq->nb[2]);
                        ggml_tensor * ik_s = ggml_view_2d(ctx0, ik_kv, n_idx_dim, n_kv,
                                ik_kv->nb[2], st*ik_kv->nb[3]);
                        ggml_tensor * psl_s = inp_view(msa->pos_slot_i, n_ps, 1, 1, 1, st*msa->pos_slot_i->nb[1]);
                        ggml_tensor * bias_s = inp_view(msa->bias, nblk, 1, n_tps, 1, st*n_tps*msa->bias->nb[1]);
                        ggml_tensor * q_s = ggml_view_3d(ctx0, Qcur, D, n_head, n_tps,
                                Qcur->nb[1], Qcur->nb[2], st*n_tps*Qcur->nb[2]);

                        // block scores: the indexer keys are gathered through the pos -> cell map first
                        // scores are unscaled, only the top-k ordering matters
                        ggml_tensor * ikp = ggml_get_rows(ctx0, ik_s, psl_s);   // [n_idx_dim, n_ps]

                        // the scores of n tokens from token t0 on take n_ps*Hd*n floats. a paged batch selects for
                        // a few tokens at a time, so that they do not grow with the ubatch
                        ggml_tensor * idx = nullptr;   // [K, Hd, n_tps] i32
                        const int64_t n_sel = msa_paged ? std::max<int64_t>(MSA_SEL_TOKENS, (n_tps + MSA_SEL_PARTS - 1)/MSA_SEL_PARTS) : n_tps;
                        for (int64_t t0 = 0; t0 < n_tps; t0 += n_sel) {
                            const int64_t n = std::min(n_sel, n_tps - t0);
                            ggml_tensor * iq_c   = n == n_tps ? iq_s   : ggml_view_3d(ctx0, iq_s, n_idx_dim, Hd, n,
                                    iq_s->nb[1], iq_s->nb[2], t0*iq_s->nb[2]);
                            ggml_tensor * bias_c = inp_view(msa->bias, nblk, 1, n, 1, (st*n_tps + t0)*msa->bias->nb[1]);

                            ggml_tensor * sc = ggml_mul_mat(ctx0, ikp,
                                    ggml_reshape_2d(ctx0, iq_c, n_idx_dim, Hd*n));
                            // the reference computes the indexer scores in F32: https://github.com/huggingface/transformers/blob/0f53828e83f2212060233d2ea552cc76617b8712/src/transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py#L562
                            ggml_prec_set_acc(sc, GGML_PREC_F32);
                            sc = ggml_reshape_3d(ctx0, sc, n_ps, Hd, n);
                            // unmapped positions (holes, padding, empty cells) come out -inf
                            if (!msa->sel_blk) {
                                sc = ggml_add(ctx0, sc, inp_view(msa->pos_mask, n_ps, 1, n, 1, (st*n_tps + t0)*msa->pos_mask->nb[1]));
                            }
                            ggml_tensor * bs = ggml_pool_2d(ctx0, sc, GGML_OP_POOL_MAX, blk, 1, blk, 1, 0, 0);
                            cb(bs, "msa_bs", il);

                            // bias the scores so locally-forced blocks always rank first
                            ggml_tensor * bsf = ggml_add(ctx0, bs, bias_c);   // [nblk, Hd, n]
                            cb(bsf, "msa_bsf", il);

                            ggml_tensor * idx_c = ggml_top_k(ctx0, bsf, K);   // [K, Hd, n] i32
                            idx = idx ? ggml_concat(ctx0, idx, idx_c, 2) : idx_c;
                        }

                        if (msa_paged) {
                            outs[st] = attn_paged(idx);
                            continue;
                        }

                        ggml_tensor * cb_s = inp_view(msa->cell_blk, n_kv, 1, 1, 1, st*msa->cell_blk->nb[1]);
                        ggml_tensor * mf_s = ggml_view_3d(ctx0, msa_mf, n_kv, n_tps, 1,
                                msa_mf->nb[1], msa_mf->nb[3], st*msa_mf->nb[3]);

                        ggml_tensor * ninf = ggml_cast(ctx0,
                                ggml_scale_bias(ctx0, bias_s, 0.0f, -1e30f),
                                GGML_TYPE_F16);                              // [nblk, 1, n_tps]
                        ninf = ggml_repeat_4d(ctx0, ninf, nblk, Hd, n_tps, 1);
                        ggml_tensor * zero = ggml_scale(ctx0,
                                ggml_cast(ctx0, idx, GGML_TYPE_F32), 0.0f);
                        ggml_tensor * bm = ggml_set_rows(ctx0,
                                ggml_reshape_3d(ctx0, ninf, 1, nblk, Hd*n_tps),
                                ggml_reshape_3d(ctx0, zero, 1, K,    Hd*n_tps),
                                ggml_reshape_2d(ctx0, idx,     K,    Hd*n_tps));
                        bm = ggml_reshape_3d(ctx0, bm, nblk, Hd, n_tps);
                        bm = ggml_cont(ctx0, ggml_permute(ctx0, bm, 0, 2, 1, 3)); // [nblk, n_tps, Hd]
                        cb(bm, "msa_block_mask", il);

                        // expand block -> cell granularity through the cell -> position block
                        // map, then combine with the causal mask. empty cells are masked by the causal mask.
                        ggml_tensor * bm2 = ggml_cont(ctx0, ggml_transpose(ctx0,
                                ggml_reshape_2d(ctx0, bm, nblk, n_tps*Hd)));       // [n_tps*Hd, nblk]
                        ggml_tensor * bmc = ggml_get_rows(ctx0, bm2, cb_s);        // [n_tps*Hd, n_kv] F32
                        ggml_tensor * bmx = ggml_cont(ctx0, ggml_transpose(ctx0, bmc));
                        bmx = ggml_reshape_3d(ctx0, bmx, n_kv, n_tps, Hd);
                        ggml_tensor * mask4 = ggml_add(ctx0, bmx, mf_s);
                        mask4 = ggml_cast(ctx0,
                                ggml_reshape_4d(ctx0, mask4, n_kv, n_tps, 1, Hd), GGML_TYPE_F16);
                        cb(mask4, "msa_mask4", il);

                        // cache views with groups on ne[3];
                        ggml_tensor * k_s = ggml_view_4d(ctx0, k, D, HKV, n_kv, 1,
                                k->nb[1], k->nb[2], k->nb[3], st*k->nb[3]);
                        ggml_tensor * v_s = ggml_view_4d(ctx0, v, D, HKV, n_kv, 1,
                                v->nb[1], v->nb[2], v->nb[3], st*v->nb[3]);
                        ggml_tensor * kfa = ggml_permute(ctx0, k_s, 0, 3, 1, 2);
                        ggml_tensor * vfa = ggml_permute(ctx0, v_s, 0, 3, 1, 2);

                        outs[st] = build_attn_msa_fa(q_s, kfa, vfa, mask4, Gp, kq_scale, il);
                    }
                    cur = outs[0];
                    for (int64_t st = 1; st < ns; ++st) {
                        cur = ggml_concat(ctx0, cur, outs[st], 1);
                    }
                }
                if (inp_attn->self_v_rot[il]) {
                    cur = llama_mul_mat_hadamard(ctx0, cur, inp_attn->self_v_rot[il]);
                }
                cb(cur, "kqv_out", il);
                if (model.layers[il].wo) {
                    cur = build_lora_mm(model.layers[il].wo, cur);
                }
            }
        }

        if (il == n_layer - 1 && inp_out_ids && !extract_last) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            // leading dense FFN (swigluoai)
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // routed experts (swigluoai MoE)
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    model.layers[il].ffn_gate_inp,
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    model.layers[il].ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SWIGLU_OAI_MOE, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
            cb(moe_out, "ffn_moe_out", il);

            // shared expert (swigluoai)
            ggml_tensor * ffn_shexp = build_ffn(cur,
                    model.layers[il].ffn_up_shexp,   NULL,
                    model.layers[il].ffn_gate_shexp, NULL,
                    model.layers[il].ffn_down_shexp, NULL,
                    NULL,
                    LLM_FFN_SWIGLU_OAI_MOE, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    if (extract_last) {
        res->t_layer_inp[n_layer] = inpL;
        if (inp_out_ids) {
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
