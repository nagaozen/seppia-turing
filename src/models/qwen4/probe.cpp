#include "models/qwen4/probe.h"

#include "core/os.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/spill/packed.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/prompt.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstdint>

namespace seppia::models::qwen4 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("qwen4") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::qwen4_35b_a3b(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;
    cfg.shared_inter_size = json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    cfg.hc_lowrank = json_int(text, "hc_lowrank", cfg.hc_lowrank);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.indexer_q_heads = json_int(text, "indexer_n_heads", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = json_int(text, "indexer_kv_heads", cfg.indexer_kv_heads);
    cfg.indexer_head_dim = json_int(text, "indexer_head_dim", cfg.indexer_head_dim);
    cfg.indexer_budget = json_int(text, "indexer_budget", cfg.indexer_budget);
    cfg.indexer_compress_ratio = json_int(text, "indexer_compress_ratio", cfg.indexer_compress_ratio);
    cfg.ple_embed_dim = json_int(text, "ple_embed_dim", cfg.ple_embed_dim);
    cfg.ple_ngram_size = json_int(text, "ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = json_int(text, "heads_per_ngram", cfg.ple_heads_per_ngram);
    cfg.ple_conv_k = json_int(text, "ple_conv_kernel_size", cfg.ple_conv_k);
    cfg.ple_vocab_base = json_int(text, "ngram_vocab_size_base", cfg.ple_vocab_base);
    cfg.ple_vocab_divisor = json_int(text, "make_ngram_vocab_size_divisible_by", cfg.ple_vocab_divisor);
    if (auto it = text.find("ple_layer_ids"); it != text.end() && it->is_array()) {
        cfg.ple_layer_idx = (!it->empty() && (*it)[0].is_number_integer()) ? ((*it)[0].get<int>() - 1) : -1;
    }
    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id =
        json_int(root, "image_token_id", json_int(text, "image_token_id", cfg.ple_image_token_id));
    if (text.contains("mtp") && text["mtp"].is_object()) {
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(3, cfg.max_mtp_depth);
    }
    finalize_standard_transformer(&view, cfg);
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    if (nextn > 0) {
        if (cfg.num_layers > nextn) cfg.num_layers -= nextn;
        cfg.num_nextn_predict_layers = nextn;
        cfg.has_mtp = true;
        cfg.max_mtp_depth = std::max(3, nextn);
    }

    cfg.shared_inter_size = gguf_int(file, pfx, "expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    cfg.hc_lowrank = gguf_int(file, pfx, "hyper_connection.low_rank", cfg.hc_lowrank);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim = gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    for (uint64_t r : gguf_u64_arr(file, pfx, "attention.compress_ratios")) {
        if (r > 0) {
            cfg.indexer_compress_ratio = static_cast<int>(r);
            break;
        }
    }
    const auto ple_layers = gguf_u64_arr(file, pfx, "ple.layers");
    if (!ple_layers.empty()) {
        cfg.ple_layer_idx = static_cast<int>(ple_layers[0]);
        cfg.ple_ngram_size = gguf_int(file, pfx, "ple.ngram_size", cfg.ple_ngram_size);
        cfg.ple_heads_per_ngram = gguf_int(file, pfx, "ple.heads_per_ngram", cfg.ple_heads_per_ngram);
        cfg.ple_conv_k = gguf_int(file, pfx, "ple.conv_kernel", cfg.ple_conv_k);
        cfg.ple_eos_token_id = gguf_int(file, pfx, "ple.eos_token_id", cfg.ple_eos_token_id);
        cfg.ple_image_token_id = gguf_int(file, pfx, "ple.image_token_id", cfg.ple_image_token_id);
        const int head_dim_ple = gguf_int(file, pfx, "embedding_length_per_layer_input", 0);
        const int n_heads_ple = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
        if (head_dim_ple > 0 && n_heads_ple > 0) cfg.ple_embed_dim = head_dim_ple * n_heads_ple;
    } else {
        cfg.ple_layer_idx = -1;
    }
    finalize_standard_transformer(nullptr, cfg);
}

constexpr std::size_t estimate_prefill_scratch_bytes(int chunk_tokens, int hidden_dim) noexcept {
    const std::size_t hidden = static_cast<std::size_t>(hidden_dim > 0 ? hidden_dim : 1);
    const std::size_t raw = static_cast<std::size_t>(chunk_tokens > 0 ? chunk_tokens : 1) *
                            hidden * 56u;
    return raw > (std::size_t{64} << 20) ? raw : (std::size_t{64} << 20);
}

std::size_t estimate_checkpoint_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt,
                                            bool has_ple) noexcept {
    constexpr std::size_t k_align = 256;
    const std::size_t gdn_b =
        static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg))) *
        (2u * math::align_up(gdn_conv_layer_elems(cfg), std::size_t{64}) +
         math::align_up(gdn_rec_layer_elems(cfg), std::size_t{64})) *
        sizeof(float);
    const std::size_t ple_b =
        has_ple ? math::align_up(ple_conv_state_bytes(cfg) / sizeof(float), std::size_t{64}) *
                      sizeof(float)
                : std::size_t{0};
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, num_full_layers(cfg)));
    const std::size_t seal_b =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u *
                  (math::align_up(kv::seal_sink_visit_bytes(cfg), k_align) +
                   math::align_up(kv::seal_win_visit_bytes(cfg), k_align))
            : std::size_t{0};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        full_layers *
        math::align_up(static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd),
                       std::size_t{64}) *
        sizeof(float);
    return gdn_b + ple_b + seal_b + tail_b;
}

// Mirror the separate gate/up conversion in load.cpp. The memory plan must
// budget the resulting Q8_0 rows, including when benchmarking GPU-only spill.
void probe_packed_spill(const checkpoint::Bundle& bundle, const ModelConfig& cfg,
                        gpu::ModelFootprint& fp, bool eligible) {
    using F = weights::ExpertFormat;
    if (cfg.hidden != 2048 || cfg.inter_size != 512 || cfg.top_k != 8 ||
        cfg.experts != 256 || fp.moe_layers.empty()) return;
    bool has_k = false;
    for (auto& layer : fp.moe_layers) {
        const std::string prefix = "blk." + std::to_string(layer.layer) + ".ffn_";
        auto format = [&](const char* suffix) -> std::optional<F> {
            const auto* tensor = bundle.find(prefix + suffix);
            if (!tensor) return std::nullopt;
            return model::storage_to_expert(tensor->storage);
        };
        auto gu = format("gate_up_exps.weight");
        if (!bundle.contains(prefix + "gate_up_exps.weight")) {
            gu = format("gate_exps.weight");
            const auto up = format("up_exps.weight");
            if (!gu || !up || !packed_spill::supported(*gu) || !packed_spill::supported(*up)) {
                eligible = false;
                continue;
            }
            if (*gu != *up) gu = F::q8_0;
        }
        const auto down = format("down_exps.weight");
        if (!gu || !down || !packed_spill::supported(*gu) || !packed_spill::supported(*down)) {
            eligible = false;
            continue;
        }
        has_k |= *gu != F::q8_0 || *down != F::q8_0;
        const auto bytes = 2 * cfg.inter_size * packed_spill::row_bytes(*gu, cfg.hidden) +
                           cfg.hidden * packed_spill::row_bytes(*down, cfg.inter_size);
        layer.expert_slab_bytes = std::max(layer.expert_slab_bytes, bytes);
    }
    if (!has_k || !eligible) return;
    fp.supports_cpu_miss_compute = true;
    fp.packed_cpu_miss_opt_in = true;
}

gpu::ModelFootprint probe_qwen4_footprint(const FootprintProbeInput& in) {
    const ModelConfig cfg = in.config.hidden > 0 ? in.config : default_config();
    gpu::ModelFootprint fp =
        probe_standard_footprint(in.model_path, cfg, in.profile, in.loras, in.vision_path,
                                 in.ple_path, in.drafter_path, in.has_drafter,
                                 in.use_pruned_unembed);
    const int eff_prefill_chunk =
        std::clamp(in.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    fp.prefill_peak_bytes = estimate_prefill_scratch_bytes(
        std::min(eff_prefill_chunk, k_min_vram_clamped_chunk), cfg.hidden);
    fp.supports_nvme_experts = false;
    bool is_safetensors = false;
    if (!in.model_path.empty()) {
        try {
            const checkpoint::Bundle bundle(in.model_path);
            is_safetensors = bundle.gguf() == nullptr;
            if (!is_safetensors && in.facts.cc() == 75) {
                probe_packed_spill(bundle, cfg, fp, in.loras.empty() && packed_spill::available());
            }
        } catch (...) {
        }
    }
    const weights::DenseFormat dense_fmt = in.profile.precision.dense;
    if (is_safetensors &&
        (dense_fmt == weights::DenseFormat::fp8 || dense_fmt == weights::DenseFormat::mxfp8 ||
         dense_fmt == weights::DenseFormat::int8 || dense_fmt == weights::DenseFormat::int4)) {
        const int hidden = cfg.hidden > 0 ? cfg.hidden : k_hidden;
        const int idx_qh = cfg.indexer_q_heads > 0 ? cfg.indexer_q_heads : k_idx_q_heads;
        const int idx_kvh = cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
        const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
        const std::size_t idx_elems =
            static_cast<std::size_t>(num_full_layers(cfg)) *
            static_cast<std::size_t>((idx_qh + idx_kvh) * idx_hd) *
            static_cast<std::size_t>(hidden);
        std::size_t ple_elems = 0;
        if (cfg.ple_layer_idx >= 0) {
            const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
            const int ple_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
            ple_elems = static_cast<std::size_t>(hc * hidden + hidden) *
                        static_cast<std::size_t>(ple_dim);
        }
        const std::size_t bf16_bytes = (idx_elems + ple_elems) * sizeof(uint16_t);
        fp.static_dense_bytes +=
            (dense_fmt == weights::DenseFormat::int4) ? (bf16_bytes * 3u / 4u) : (bf16_bytes / 2u);
    }
    const bool has_fp8 =
        in.facts.cc_major > 0
            ? in.facts.has_fp8
            : (in.profile.precision.kv == kv::Format::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::fp8 ||
               in.profile.precision.dense == weights::DenseFormat::mxfp8);
    const kv::Format default_kv = has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = true;
    const std::size_t full_layers = static_cast<std::size_t>(num_full_layers(cfg));
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if (!is_supported_kv_format(fmt)) {
            fp.kv_by_format[i] = gpu::KvFormatFootprint{};
            continue;
        }
        const int page_tokens = kernels::attn::k_kv_page_tokens;
        const KvLayerBytes page_lb = single_layer_kv_bytes(fmt, page_tokens, cfg);
        const std::size_t page_bytes = full_layers * page_lb.sum();
        const std::size_t planes_per_layer = page_lb.aux > 0 ? 4u : 3u;
        fp.kv_by_format[i] = gpu::KvFormatFootprint{
            .page_tokens = page_tokens,
            .bytes_per_page = page_bytes,
            .fixed_bytes = kv::fixed_bytes(fmt, cfg),
            .vmm_rounding_bytes = kv_vmm_rounding_bytes(num_full_layers(cfg), planes_per_layer),
        };
    }
    const kv::Format probe_kv_fmt = is_supported_kv_format(in.profile.precision.kv)
                                        ? in.profile.precision.kv
                                        : fp.default_kv_format;
    const bool has_ple = cfg.ple_layer_idx >= 0;
    const std::size_t ckpt_bytes = estimate_checkpoint_state_bytes(cfg, probe_kv_fmt, has_ple);
    fp.has_slot_checkpoints = (num_gdn_layers(cfg) > 0 || has_ple);
    fp.bytes_per_checkpoint = fp.has_slot_checkpoints ? ckpt_bytes : std::size_t{0};
    fp.bytes_per_slot_state = std::max(fp.bytes_per_slot_state, ckpt_bytes);
    FinalizeReserveInput fin{};
    fin.model = cfg;
    fin.kv_fmt = probe_kv_fmt;
    fin.prefill_chunk_tokens = eff_prefill_chunk;
    if (has_ple) {
        const int dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
        fin.ple_slot_bytes = choose_ple_ring_bytes(PleRingBudget{
            .chunk_tokens = eff_prefill_chunk,
            .min_step_rows = k_max_step_rows,
            .per_tok_bytes = static_cast<std::size_t>(dim) * sizeof(uint16_t),
            .vram_bytes = in.facts.vram_bytes,
            .ram_avail_bytes = os::ram_available_bytes(),
            .ram_headroom_bytes = os::host_pin_headroom_bytes(),
            .host_pin_limit_bytes = os::host_pin_limit_bytes(),
        });
    }
    fin.has_ple = has_ple;
    fin.enable_spec = in.has_drafter;
    fin.kv_grow = true;
    fin.slot_state_bytes = fp.bytes_per_slot_state;
    const std::size_t non_prefill_extra =
        vram::sat_sub(estimate_non_prefill_reserve_bytes(fin), fp.bytes_per_slot_state);
    fp.decode_scratch_bytes = std::max(fp.decode_scratch_bytes, non_prefill_extra);
    return fp;
}

}

std::size_t estimate_slot_state_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                      int max_pages_per_slot) noexcept {
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, max_pages_per_slot)) * sizeof(int32_t);
    return estimate_checkpoint_state_bytes(cfg, kv_fmt, has_ple) + bt_b;
}

std::size_t estimate_spec_verify_row_bytes(const ModelConfig& cfg, kv::Format kv_fmt, bool has_ple,
                                           int num_taps) noexcept {
    const int k_heads = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    const int hidden = std::max(1, cfg.hidden);
    const int hc_dim = hc_count * hidden;
    const int idx_kv_heads =
        cfg.indexer_kv_heads > 0 ? cfg.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t gdn_layers = static_cast<std::size_t>(std::max(0, num_gdn_layers(cfg)));
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, num_full_layers(cfg)));

    const std::size_t gdn_row =
        2u * gdn_layers * static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(uint16_t);
    const std::size_t ple_row =
        has_ple ? static_cast<std::size_t>(hc_dim) * sizeof(uint16_t) : std::size_t{0};
    const std::size_t qsa_row =
        full_layers * static_cast<std::size_t>(idx_kv_heads * idx_hd) * sizeof(uint16_t);
    const std::size_t seal_row =
        kv::is_sealed(kv_fmt)
            ? full_layers * 2u * static_cast<std::size_t>(cfg.kv_heads * cfg.head_dim) *
                  sizeof(uint16_t)
            : std::size_t{0};
    const std::size_t logits_row =
        static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);
    const std::size_t taps_row =
        num_taps > 0 ? static_cast<std::size_t>(num_taps) * static_cast<std::size_t>(hidden) *
                           sizeof(uint16_t)
                     : std::size_t{0};
    return gdn_row + ple_row + qsa_row + seal_row + logits_row + taps_row;
}

std::size_t estimate_non_prefill_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    const ModelConfig& m = in.model;
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, m.hidden));
    const int max_pages = in.max_ctx_tokens > 0
                              ? math::ceil_div(in.max_ctx_tokens, kernels::attn::k_kv_page_tokens)
                              : 1;
    const std::size_t slot0_bytes =
        in.slot_state_bytes > 0 ? in.slot_state_bytes
                                : estimate_slot_state_bytes(m, in.kv_fmt, in.has_ple, max_pages);
    const int base_stash_rows = in.enable_spec ? k_max_decode_m : 1;
    const std::size_t verify_row_bytes =
        in.spec_verify_row_bytes > 0
            ? in.spec_verify_row_bytes
            : estimate_spec_verify_row_bytes(m, in.kv_fmt, in.has_ple, 0);
    const std::size_t decode_bytes =
        in.measured_decode_scratch_bytes > 0
            ? in.measured_decode_scratch_bytes
            : std::max<std::size_t>(std::size_t{64} << 20, hidden * 16384u);

    std::size_t ple_dev_bytes = 0;
    if (in.has_ple) {
        const std::size_t ple_dim =
            static_cast<std::size_t>(m.ple_embed_dim > 0 ? m.ple_embed_dim : k_ple_embed_dim);
        const std::size_t per_tok_bytes = ple_dim * sizeof(uint16_t);
        const auto slot = in.ple_slot_bytes ? in.ple_slot_bytes : choose_ple_ring_bytes(PleRingBudget{
            .chunk_tokens = in.prefill_chunk_tokens,
            .min_step_rows = k_max_step_rows,
            .per_tok_bytes = per_tok_bytes,
        });
        ple_dev_bytes = vram::sat_add(slot, slot);
    }

    std::size_t vmm_round_bytes = 0;
    if (!in.kv_grow) {
        const KvLayerBytes page_lb =
            single_layer_kv_bytes(in.kv_fmt, kernels::attn::k_kv_page_tokens, m);
        const std::size_t planes_per_layer = page_lb.aux > 0 ? 4u : 3u;
        vmm_round_bytes = kv_vmm_rounding_bytes(num_full_layers(m), planes_per_layer);
    }

    std::size_t total = in.pruned_unembed_bytes;
    total = vram::sat_add(total, slot0_bytes);
    total = vram::sat_add(total, static_cast<std::size_t>(base_stash_rows) * verify_row_bytes);
    total = vram::sat_add(total, decode_bytes);
    total = vram::sat_add(total, ple_dev_bytes);
    total = vram::sat_add(total, vmm_round_bytes);
    return total;
}

int resolve_finalize_prefill_chunk(const FinalizeReserveInput& in) noexcept {
    int target_chunk = std::clamp(in.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
    if (in.max_ctx_tokens > 0) target_chunk = std::min(target_chunk, in.max_ctx_tokens);
    if (in.has_ple && in.ple_max_stage_tokens > 0) {
        target_chunk = std::min(target_chunk, in.ple_max_stage_tokens);
    }
    return clamp_prefill_chunk_to_vram(
               target_chunk, k_min_vram_clamped_chunk, in.est_free_bytes, in.plan_scratch_bytes,
               in.pruned_unembed_bytes, in.vram_floor_bytes, estimate_non_prefill_reserve_bytes(in),
               [&](int c) noexcept { return estimate_prefill_scratch_bytes(c, in.model.hidden); })
        .chunk_tokens;
}

std::size_t estimate_finalize_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    if (in.batch_pool_initialized) return in.pruned_unembed_bytes;

    const int target_chunk = resolve_finalize_prefill_chunk(in);
    const std::size_t prefill_bytes =
        in.measured_prefill_scratch_bytes > 0
            ? in.measured_prefill_scratch_bytes
            : estimate_prefill_scratch_bytes(target_chunk, in.model.hidden);
    return vram::sat_add(estimate_non_prefill_reserve_bytes(in), prefill_bytes);
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen4,
        .name = "qwen4",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_qwen4_footprint,
        .caps =
            FamilyCaps{
                .default_drafter = draft::Kind::mtp,
                .default_drafter_requires_mtp = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                .max_dflash2_cascade_passes = 2,
            },
    };
    return k_family;
}

}
