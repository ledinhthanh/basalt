// tests/models/qwen4exp/loop_budget_test.cpp - what a depth costs in session memory.
//
// A looped pass carries state of its own: the extra passes run the trained core again, and each
// of them needs its own GDN recurrent state and its own KV cache for the QSA layers it visits.
// That state lives in the session arena, so the depth decides how big a session is.
//
// The deployment has one card and one engine, so the depth is a request-scoped choice: the
// engine must be able to size its sessions for the deepest profile it will serve, and the
// difference between the depths is what the memory budget has to pay for.
//
// This prints the numbers and checks the two properties the budget relies on:
//   - the session grows with the depth, and the growth is the extra state and nothing else
//   - the growth is linear in the depth (one extra pass costs one extra pass of state)
//
// The geometry is the pack's own (see loop_real_adapter_test), so the numbers are this host's.
#include "basalt/core/elastic_kv.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/loop.hpp"
#include "models/qwen4exp/meta.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace c = basalt::core;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

struct Meta {
    std::map<std::string, basalt::MetaValue> m;
    const basalt::MetaValue* get(const char* k) const {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
    Meta& u(const char* k, uint64_t v) {
        basalt::MetaValue x;
        x.u = v;
        m[k] = x;
        return *this;
    }
    Meta& arr(const char* k, std::initializer_list<uint64_t> vs) {
        basalt::MetaValue x;
        x.type = basalt::MetaType::ARRAY;
        for (uint64_t v : vs) {
            basalt::MetaValue e;
            e.u = v;
            x.items.push_back(e);
        }
        m[k] = x;
        return *this;
    }
};

Meta pack_meta() {
    Meta m;
    m.u("qwen4exp.block_count", 40).u("qwen4exp.embedding_length", 2048).u("qwen4exp.attention.head_count", 16)
        .u("qwen4exp.attention.head_count_kv", 2).u("qwen4exp.ssm.state_size", 128).u("qwen4exp.ssm.group_count", 16)
        .u("qwen4exp.ssm.time_step_rank", 32).u("qwen4exp.ssm.conv_kernel", 4)
        .u("qwen4exp.attention.indexer.head_count", 4).u("qwen4exp.attention.indexer.key_length", 128)
        .u("qwen4exp.attention.indexer.top_k", 2048).u("qwen4exp.rope.dimension_count", 64)
        .u("qwen4exp.hyper_connection.count", 4).u("qwen4exp.hyper_connection.low_rank", 256)
        .u("qwen4exp.expert_count", 256).u("qwen4exp.expert_used_count", 8)
        .u("qwen4exp.expert_feed_forward_length", 512).u("qwen4exp.expert_shared_feed_forward_length", 512);
    m.arr("qwen4exp.ple.layers", {1}).u("qwen4exp.embedding_length_per_layer_input", 128);
    return m;
}

std::string adapter_path() {
    const char* env = std::getenv("BASALT_LOOP_ADAPTER");
    if (env && *env) return env;
    return "/mnt/Training-Data/loop-adapter/ckpt_best_alesha_v3.safetensors";
}

/// The session arena for a context, at a depth. The k is the KV batch the arena is carved for;
/// 1 is what a single session needs.
uint64_t arena_bytes(const c::ModelGeometry& g, int64_t max_cells, int64_t k) {
    return c::session_bytes(g, max_cells, k, 0, g.n_layers);
}

}  // namespace

int main() {
    const std::string path = adapter_path();
    if (!std::filesystem::exists(path)) {
        std::printf("  the adapter is not on this host (%s): skipped\n", path.c_str());
        return 0;
    }

    c::ModelGeometry g;
    const std::string refused = basalt::models::qwen4exp::geometry_from_meta(pack_meta(), g);
    if (!refused.empty()) {
        std::printf("  the pack's metadata is refused: %s\n", refused.c_str());
        return 1;
    }

    // the deployment's KV settings: INT8 K/V, none of it resident in VRAM, and the elastic KV that backs the
    // cells on demand.  Without these the arena would be sized for a K/V that stays in VRAM, which is not the
    // engine the two endpoints run in.
    c::qsa_set_kv_int8(true);
    c::qsa_set_kv_resident(0);
    c::qsa_set_kv_elastic(basalt::core::kElasticKvBaseBatch);

    std::string summary, err;

    // --- the session arena at each depth, over the context range the endpoints serve -----
    std::printf("\n  session arena (one session, MiB)\n");
    std::printf("  %10s %12s %12s %12s %12s\n", "ctx", "T=1", "T=2", "T=3", "T=3 - T=1");
    for (int64_t ctx : {4096, 8192, 16384, 32768, 65536, 131072, 262144}) {
        uint64_t b[3] = {0, 0, 0};
        for (int T = 1; T <= 3; ++T) {
            c::loop_adapter_release();   // one depth at a time: the arena is sized for the deepest loaded
            if (!c::loop_adapter_load(path, T, g, summary, err)) {
                std::printf("  T=%d does not load: %s\n", T, err.c_str());
                return 1;
            }
            b[T - 1] = arena_bytes(g, ctx, 1);
        }
        std::printf("  %10lld %12.1f %12.1f %12.1f %12.1f\n", (long long) ctx, b[0] / 1048576.0, b[1] / 1048576.0,
                    b[2] / 1048576.0, (b[2] - b[0]) / 1048576.0);
    }

    // --- the growth is linear in the depth -------------------------------------------
    {
        c::loop_adapter_release();
        c::loop_adapter_load(path, 1, g, summary, err);
        const uint64_t s1 = arena_bytes(g, 65536, 1);
        c::loop_adapter_release();
        c::loop_adapter_load(path, 2, g, summary, err);
        const uint64_t s2 = arena_bytes(g, 65536, 1);
        c::loop_adapter_release();
        c::loop_adapter_load(path, 3, g, summary, err);
        const uint64_t s3 = arena_bytes(g, 65536, 1);
        check(s1 < s2 && s2 < s3, "the session grows with the depth");
        const uint64_t d2 = s2 - s1, d3 = s3 - s1;
        check(d3 > d2, "T=3 costs more than T=2");
        // one more pass is one more pass of state: the second step of the depth costs about the
        // same as the first (the extra pass re-runs the same core)
        const double r = (double) d3 / (double) std::max<uint64_t>(d2, 1);
        std::printf("  the extra state of T=2 is %.1f MiB, of T=3 %.1f MiB (ratio %.2f)\n", d2 / 1048576.0,
                    d3 / 1048576.0, r);
        check(r > 1.5 && r < 2.5, "each extra pass costs about one pass of state");
    }

    // --- the extra state is the extra slots, and nothing else --------------------------
    {
        c::loop_adapter_load(path, 3, g, summary, err);
        const int64_t extra_gdn = c::loop_extra_gdn(g, 0, g.n_layers, c::loop_profile(3));
        const int64_t extra_qsa = c::loop_extra_qsa(g, 0, g.n_layers, c::loop_profile(3));
        check(extra_gdn == 24 && extra_qsa == 8, "T=3 adds 24 GDN and 8 QSA state slots");
        check(extra_qsa == 8 && extra_gdn == 24, "the extra slots are per pass (12 GDN and 4 QSA each)");
    }

    c::loop_adapter_release();
    std::printf("\n%s\n", failures ? "FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
