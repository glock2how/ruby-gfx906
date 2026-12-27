// Convert TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (HuggingFace model.safetensors + config.json)
// into a compact Ruby GGUF drafter (Q4_K or Q8_0 layers + BF16 conv_proj/selector + F32 norms/conv_base).
// Uses ggml's own exact quantizer (ggml_quantize_chunk) and GGUF writer.
#include "ggml.h"
#include "gguf.h"
#include <nlohmann/json.hpp>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct SfTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off0 = 0;
    size_t off1 = 0;
};

struct MappedFile {
    int fd = -1;
    uint8_t * ptr = nullptr;
    size_t len = 0;
    ~MappedFile() {
        if (ptr && ptr != MAP_FAILED) munmap(ptr, len);
        if (fd >= 0) close(fd);
    }
    void open(const std::string & path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("cannot stat " + path);
        len = (size_t) st.st_size;
        ptr = (uint8_t *) mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { ptr = nullptr; throw std::runtime_error("mmap failed: " + path); }
    }
};

static std::string map_name(const std::string & hf, bool & is_weight_quant, bool & is_bf16_keep) {
    is_weight_quant = false;
    is_bf16_keep = false;
    if (hf == "fc.weight") { is_weight_quant = true; return "fc.weight"; }
    if (hf == "hidden_norm.weight") return "enc.output_norm.weight";
    if (hf == "norm.weight") return "output_norm.weight";
    if (hf == "candidate_selector.hidden_projection.weight") { is_bf16_keep = true; return "selector_hidden.weight"; }
    if (hf == "candidate_selector.predecessor_codebook")     { is_bf16_keep = true; return "selector_predecessor.weight"; }
    if (hf == "candidate_selector.successor_codebook")       { is_bf16_keep = true; return "selector_successor.weight"; }
    if (hf.rfind("layers.", 0) == 0) {
        const size_t dot = hf.find('.', 7);
        if (dot == std::string::npos) return "";
        const std::string L = hf.substr(7, dot - 7);
        const std::string s = hf.substr(dot + 1);
        const std::string p = "blk." + L + ".";
        if (s == "input_layernorm.weight")              return p + "attn_norm.weight";
        if (s == "post_attention_layernorm.weight")     return p + "ffn_norm.weight";
        if (s == "self_attn.q_norm.weight")             return p + "attn_q_norm.weight";
        if (s == "self_attn.k_norm.weight")             return p + "attn_k_norm.weight";
        if (s == "self_attn.q_proj.weight")             { is_weight_quant = true; return p + "attn_q.weight"; }
        if (s == "self_attn.k_proj.weight")             { is_weight_quant = true; return p + "attn_k.weight"; }
        if (s == "self_attn.v_proj.weight")             { is_weight_quant = true; return p + "attn_v.weight"; }
        if (s == "self_attn.o_proj.weight")             { is_weight_quant = true; return p + "attn_output.weight"; }
        if (s == "mlp.gate_proj.weight")                { is_weight_quant = true; return p + "ffn_gate.weight"; }
        if (s == "mlp.up_proj.weight")                  { is_weight_quant = true; return p + "ffn_up.weight"; }
        if (s == "mlp.down_proj.weight")                { is_weight_quant = true; return p + "ffn_down.weight"; }
        if (s == "attention_conv.base_kernel")          return p + "attn_conv_base";
        if (s == "attention_conv.kernel_projection.weight") { is_bf16_keep = true; return p + "attn_conv_proj.weight"; }
        if (s == "mlp_conv.base_kernel")                return p + "ffn_conv_base";
        if (s == "mlp_conv.kernel_projection.weight")   { is_bf16_keep = true; return p + "ffn_conv_proj.weight"; }
    }
    return "";
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <hf_dflash2_dir> <out.gguf> [--q8 | --q4k]\n", argv[0]);
        return 1;
    }
    const std::string in_dir = argv[1];
    const std::string out_path = argv[2];
    ggml_type qtype = GGML_TYPE_Q4_K;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--q8") qtype = GGML_TYPE_Q8_0;
        else if (std::string(argv[i]) == "--q4k") qtype = GGML_TYPE_Q4_K;
        else { fprintf(stderr, "unknown flag %s\n", argv[i]); return 1; }
    }

    try {
        std::ifstream cf(in_dir + "/config.json");
        if (!cf) throw std::runtime_error("cannot read " + in_dir + "/config.json");
        json cfg = json::parse(cf);
        const auto & dc = cfg.at("dflash_config");

        MappedFile sf;
        sf.open(in_dir + "/model.safetensors");
        if (sf.len < 8) throw std::runtime_error("safetensors too small");
        uint64_t hlen = 0;
        memcpy(&hlen, sf.ptr, 8);
        if (8 + hlen > sf.len) throw std::runtime_error("safetensors header truncated");
        const size_t data_base = 8 + (size_t) hlen;
        json hdr = json::parse(std::string((const char *) sf.ptr + 8, (size_t) hlen));

        std::map<std::string, SfTensor> st;
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            SfTensor t;
            t.dtype = it.value().at("dtype").get<std::string>();
            t.shape = it.value().at("shape").get<std::vector<int64_t>>();
            t.off0 = it.value().at("data_offsets")[0].get<size_t>();
            t.off1 = it.value().at("data_offsets")[1].get<size_t>();
            st[it.key()] = std::move(t);
        }
        fprintf(stderr, "Loaded safetensors: %zu tensors, quantizing main weights to %s\n",
                st.size(), ggml_type_name(qtype));

        struct OutTensor {
            std::string name;
            ggml_type type;
            int64_t ne[4] = {1, 1, 1, 1};
            int n_dims = 1;
            std::vector<uint8_t> data;
        };
        std::vector<OutTensor> outs;
        outs.reserve(st.size());

        ggml_quantize_init(qtype);

        for (const auto & kv : st) {
            const std::string & hf_name = kv.first;
            const SfTensor & src = kv.second;
            bool is_wq = false, is_bf = false;
            const std::string gname = map_name(hf_name, is_wq, is_bf);
            if (gname.empty()) throw std::runtime_error("unmapped tensor: " + hf_name);
            if (src.dtype != "BF16") throw std::runtime_error("expected BF16 for " + hf_name + ", got " + src.dtype);

            OutTensor o;
            o.name = gname;
            o.n_dims = (int) src.shape.size();
            for (int d = 0; d < o.n_dims; ++d) o.ne[d] = src.shape[o.n_dims - 1 - d];
            const size_t n_elem = (size_t) o.ne[0] * (size_t) o.ne[1] * (size_t) o.ne[2] * (size_t) o.ne[3];
            const uint16_t * bf_src = (const uint16_t *) (sf.ptr + data_base + src.off0);
            if (src.off1 - src.off0 != n_elem * 2) throw std::runtime_error("size mismatch: " + hf_name);

            if (is_bf) {
                o.type = GGML_TYPE_BF16;
                o.data.resize(n_elem * 2);
                memcpy(o.data.data(), bf_src, n_elem * 2);
            } else if (is_wq) {
                o.type = qtype;
                const int64_t nrows = o.ne[1];
                const int64_t ncols = o.ne[0];
                const size_t row_bytes = ggml_row_size(qtype, ncols);
                o.data.resize((size_t) nrows * row_bytes);
                #pragma omp parallel
                {
                    std::vector<float> row_f32((size_t) ncols);
                    #pragma omp for schedule(static)
                    for (int64_t r = 0; r < nrows; ++r) {
                        const uint16_t * rp = bf_src + (size_t) r * (size_t) ncols;
                        for (int64_t c = 0; c < ncols; ++c) row_f32[(size_t) c] = bf16_to_f32(rp[c]);
                        ggml_quantize_chunk(qtype, row_f32.data(), o.data.data() + (size_t) r * row_bytes,
                                            0, 1, ncols, nullptr);
                    }
                }
            } else {
                o.type = GGML_TYPE_F32;
                o.data.resize(n_elem * 4);
                float * dst = (float *) o.data.data();
                for (size_t i = 0; i < n_elem; ++i) dst[i] = bf16_to_f32(bf_src[i]);
            }
            outs.push_back(std::move(o));
        }

        // Build ggml metadata context + GGUF context
        const size_t n_tensors = outs.size();
        ggml_init_params gp{ggml_tensor_overhead() * (n_tensors + 4), nullptr, true};
        ggml_context * gctx = ggml_init(gp);
        gguf_context * uctx = gguf_init_empty();

        gguf_set_val_str(uctx, "general.architecture", "dflash");
        gguf_set_val_str(uctx, "general.name", "NemoChonk-Nano-95B-A7B-DFlash2");
        gguf_set_val_u32(uctx, "dflash.block_count", cfg.at("num_hidden_layers").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.embedding_length", cfg.at("hidden_size").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.feed_forward_length", cfg.at("intermediate_size").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.attention.head_count", cfg.at("num_attention_heads").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.attention.head_count_kv", cfg.at("num_key_value_heads").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.attention.key_length", cfg.at("head_dim").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.attention.value_length", cfg.at("head_dim").get<uint32_t>());
        gguf_set_val_f32(uctx, "dflash.attention.layer_norm_rms_epsilon", cfg.at("rms_norm_eps").get<float>());
        gguf_set_val_f32(uctx, "dflash.rope.freq_base", cfg.at("rope_theta").get<float>());
        gguf_set_val_u32(uctx, "dflash.attention.sliding_window", cfg.at("sliding_window").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.attention.causal", cfg.value("is_causal", false) ? 1u : 0u);
        gguf_set_val_u32(uctx, "dflash.block_size", dc.at("block_size").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.conv_kernel_size", dc.at("conv_kernel_size").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.conv_group_size", dc.at("conv_group_size").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.selector_rank", dc.at("selector_rank").get<uint32_t>());
        gguf_set_val_u32(uctx, "dflash.selector_top_k", dc.at("selector_top_k").get<uint32_t>());
        gguf_set_val_u32(uctx, "tokenizer.ggml.mask_token_id", dc.at("mask_token_id").get<uint32_t>());
        gguf_set_val_str(uctx, "dflash.hidden_activation", cfg.value("hidden_act", std::string("silu")).c_str());
        gguf_set_val_str(uctx, "dflash.target_feature_tap", dc.value("tap_mode", std::string("block_readout")).c_str());

        std::vector<int32_t> tl;
        for (auto v : dc.at("target_layer_ids")) tl.push_back(v.get<int32_t>());
        gguf_set_arr_data(uctx, "dflash.target_layers", GGUF_TYPE_INT32, tl.data(), tl.size());

        std::vector<int32_t> swa_pat;
        for (auto & s : cfg.at("layer_types")) swa_pat.push_back(s.get<std::string>() == "sliding_attention" ? 1 : 0);
        gguf_set_arr_data(uctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa_pat.data(), swa_pat.size());

        std::vector<int32_t> rope_pat(swa_pat.size(), 1);
        if (cfg.contains("no_rope_layers")) {
            for (auto l : cfg.at("no_rope_layers")) {
                int idx = l.get<int>();
                if (idx >= 0 && idx < (int) rope_pat.size()) rope_pat[idx] = 0;
            }
        }
        gguf_set_arr_data(uctx, "dflash.attention.rope_pattern", GGUF_TYPE_INT32, rope_pat.data(), rope_pat.size());

        size_t total_bytes = 0;
        for (auto & o : outs) {
            ggml_tensor * t = ggml_new_tensor(gctx, o.type, o.n_dims, o.ne);
            ggml_set_name(t, o.name.c_str());
            t->data = o.data.data();
            gguf_add_tensor(uctx, t);
            total_bytes += o.data.size();
        }

        fprintf(stderr, "Writing %s (%.1f MB tensor data)...\n", out_path.c_str(), total_bytes / 1e6);
        if (!gguf_write_to_file(uctx, out_path.c_str(), false))
            throw std::runtime_error("gguf_write_to_file failed: " + out_path);

        gguf_free(uctx);
        ggml_free(gctx);
        fprintf(stderr, "Done: %s\n", out_path.c_str());
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-dflash-quant error: %s\n", e.what());
        return 1;
    }
}
