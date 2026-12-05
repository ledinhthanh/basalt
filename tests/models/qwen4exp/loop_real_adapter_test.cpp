// tests/models/qwen4exp/loop_real_adapter_test.cpp - the shipped checkpoint on this host.
//
// The upstream loop_loader test builds a synthetic checkpoint; this one loads the released
// ckpt_best_alesha_v3 (the Qwen4-35B-A3B looped adapter) against the geometry the pack on this
// host declares, and checks what the deployment needs:
//
//   - the checkpoint loads for T = 1, 2 and 3, and refuses T = 4 (past max_trained_passes)
//   - the core is the trained range [12, 28) and the mixers land on the four QSA boundary
//     layers inside it (15, 19, 23, 27)
//   - the schedule has the depth the configuration says: 40 + (T-1) * 16 layer steps
//   - the per-pass GDN/QSA state slots grow with the depth and are separate per pass
//   - T = 1 is the plain schedule: no entry, no mixer, no extra state slot
//   - the fold is per-depth: the gate rows a depth reads differ from another depth's
//   - the refusals the deployment depends on (a depth past training, a foreign geometry)
//
// The geometry comes from geometry_from_meta on the pack's own metadata keys, the same path
// production takes, so a geometry change in the pack shows up here rather than in the loader.
//
// The test is skipped (exit 0) when the checkpoint is not on this host, so it never fails a
// build machine that has no adapter.
#include "basalt/models/qwen4exp/loop.hpp"
#include "models/qwen4exp/meta.hpp"

#include <cuda_runtime.h>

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

/// The pack's metadata, as the key/value pairs the pack declares (basalt::models::qwen4exp's
/// geometry reader takes anything with a get()).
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

/// The Qwen4-35B-A3B pack on this host: 40 layers, 2048 wide, 256 experts (top 8), the a3b shape.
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

/// The first value of a device table.
float first_at(const void* device) {
    float value = 0;
    if (cudaMemcpy(&value, device, sizeof value, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("reading an uploaded table failed");
    return value;
}

}  // namespace

int main() {
    const std::string path = adapter_path();
    if (!std::filesystem::exists(path)) {
        std::printf("  the adapter is not on this host (%s): skipped\n", path.c_str());
        return 0;
    }

    // --- the geometry the deployment runs on -------------------------------------
    c::ModelGeometry g;
    const std::string refused = basalt::models::qwen4exp::geometry_from_meta(pack_meta(), g);
    check(refused.empty(), "the pack's metadata gives a geometry the engine runs: " + refused);
    if (!refused.empty()) return 1;
    check(g.n_layers == 40 && g.n_embd == 2048 && g.hc == 4 && g.qsa_interval == 4 && g.n_expert == 256,
          "the geometry is this pack's (40 layers, 2048 wide, hc 4, QSA every 4th, 256 experts)");

    std::string summary, err;

    // --- the checkpoint loads, and the summary says what was read -----------------
    for (int T : {1, 2, 3}) {
        const bool ok = c::loop_adapter_load(path, T, g, summary, err);
        check(ok, "T=" + std::to_string(T) + " loads: " + (ok ? summary : err));
        if (!ok) continue;
        const c::LoopProfile& prof = *c::loop_profile(T);
        const c::LoopConfig& cfg = prof.cfg;
        check(cfg.core_lb == 12 && cfg.core_le == 28, "the core is the trained range [12, 28)");
        check(cfg.core_len() == 16, "the core is 16 layers");
        check(cfg.coda == 8, "the coda is the 8 layers after the core");
        check(cfg.mixer_layers == std::vector<int64_t>({15, 19, 23, 27}), "the mixers are on the four QSA boundary layers");
        check(cfg.n_slots == 7, "seven conditioning slots");
        check(cfg.max_slot == 1, "the slot cap is max_trained_passes - 2");

        // --- the schedule: 40 layers at T=1, 40 + (T-1) * 16 with the adapter -----
        const std::vector<c::LoopStep> steps = c::loop_schedule(g, 0, g.n_layers, &prof);
        const int64_t want = 40 + (int64_t) (T - 1) * 16;
        check((int64_t) steps.size() == want, "the schedule has " + std::to_string(want) + " steps");

        int entries = 0, mixers = 0, enabled_mixers = 0;
        int64_t gdn_slots = 0, qsa_slots = 0;
        for (const c::LoopStep& s : steps) {
            if (s.entry) ++entries;
            if (s.mixer >= 0) ++mixers;
            if (s.gdn_slot >= 0) gdn_slots = std::max(gdn_slots, s.gdn_slot + 1);
            if (s.qsa_slot >= 0) qsa_slots = std::max(qsa_slots, s.qsa_slot + 1);
        }
        for (const auto& m : prof.w.mixer)
            if (m.rank) ++enabled_mixers;
        check(entries == (T >= 2 ? T - 1 : 0), "the workspace entry runs once per extra pass");
        check(mixers == (T >= 2 ? (T - 1) * 4 : 0), "the mixers run on the four boundary layers of each extra pass");
        check(enabled_mixers == (T >= 2 ? (T - 1) * 4 : 0), "exactly those mixers carry a table");
        check(gdn_slots == 30 + (int64_t) (T - 1) * 12, "the GDN slots are the base ones plus the core's per pass");
        check(qsa_slots == 10 + (int64_t) (T - 1) * 4, "the QSA slots are the base ones plus the core's per pass");

        // --- the mixers are on the QSA boundary layers of the core ----------------
        bool mix_ok = true;
        for (const c::LoopStep& s : steps) {
            if (s.mixer < 0) continue;
            if (s.core < 0 || s.core >= 16) mix_ok = false;
            if (s.layer < 12 || s.layer >= 28) mix_ok = false;
        }
        check(mix_ok, "every mixer sits inside the core");

        // --- the per-pass state is separate: no slot is shared by two passes -------
        std::vector<std::vector<int64_t>> gdn_by_pass, qsa_by_pass;
        for (const c::LoopStep& s : steps) {
            if (s.gdn_slot < 0) continue;
            if ((int) gdn_by_pass.size() <= s.pass) gdn_by_pass.resize(s.pass + 1);
            gdn_by_pass[(size_t) s.pass].push_back(s.gdn_slot);
        }
        for (const c::LoopStep& s : steps) {
            if (s.qsa_slot < 0) continue;
            if ((int) qsa_by_pass.size() <= s.pass) qsa_by_pass.resize(s.pass + 1);
            qsa_by_pass[(size_t) s.pass].push_back(s.qsa_slot);
        }
        bool disjoint = true;
        for (size_t i = 0; i < gdn_by_pass.size(); ++i)
            for (size_t j = i + 1; j < gdn_by_pass.size(); ++j)
                for (int64_t a : gdn_by_pass[i])
                    for (int64_t b : gdn_by_pass[j]) disjoint &= a != b;
        for (size_t i = 0; i < qsa_by_pass.size(); ++i)
            for (size_t j = i + 1; j < qsa_by_pass.size(); ++j)
                for (int64_t a : qsa_by_pass[i])
                    for (int64_t b : qsa_by_pass[j]) disjoint &= a != b;
        check(disjoint, "no two passes share a GDN or QSA state slot");
    }

    // --- T past the trained limit is refused --------------------------------------
    {
        const bool ok = c::loop_adapter_load(path, 4, g, summary, err);
        check(!ok && err.find("trained for 1..3 passes") != std::string::npos, "T=4 is refused: " + err);
    }

    // --- a geometry that does not match the checkpoint is refused -----------------
    {
        c::ModelGeometry bad = g;
        bad.n_embd = 2560;   // the Flash-Next width
        const bool ok = c::loop_adapter_load(path, 2, bad, summary, err);
        check(!ok && err.find("do not match the model geometry") != std::string::npos,
              "a mismatched geometry is refused: " + err);
    }

    // --- the state slots grow with the depth --------------------------------------
    {
        c::loop_adapter_load(path, 2, g, summary, err);
        const int64_t gdn2 = c::loop_extra_gdn(g, 0, g.n_layers, c::loop_profile(2));
        const int64_t qsa2 = c::loop_extra_qsa(g, 0, g.n_layers, c::loop_profile(2));
        c::loop_adapter_load(path, 3, g, summary, err);
        const int64_t gdn3 = c::loop_extra_gdn(g, 0, g.n_layers, c::loop_profile(3));
        const int64_t qsa3 = c::loop_extra_qsa(g, 0, g.n_layers, c::loop_profile(3));
        check(gdn2 == 12 && qsa2 == 4, "T=2 adds 12 GDN and 4 QSA slots");
        check(gdn3 == 24 && qsa3 == 8, "T=3 adds 24 GDN and 8 QSA slots");
    }

    // --- the tap pass is the last pass inside the core ----------------------------
    {
        c::loop_adapter_load(path, 3, g, summary, err);
        const c::LoopProfile* p3 = c::loop_profile(3);
        check(c::loop_tap_pass(15, p3) == 2, "the draft tap reads the last core pass at T=3");
        check(c::loop_tap_pass(5, p3) == 0, "the draft tap outside the core reads pass 0");
        check(c::loop_tap_pass(30, p3) == 0, "the draft tap in the coda reads pass 0");
    }

    // --- the fold is per-depth: the gates a depth reads differ --------------------
    // The rem row is read at slot(passes-1-pass), so T=2 and T=3 fold different gates
    // out of the same checkpoint; the device tables cannot be shared between depths.
    {
        c::loop_adapter_load(path, 2, g, summary, err);
        const float g2 = first_at(c::loop_profile(2)->w.entry[0].gm);
        const int64_t e2 = c::loop_profile(2)->w.entry.size();
        c::loop_adapter_load(path, 3, g, summary, err);
        const float g3 = first_at(c::loop_profile(3)->w.entry[0].gm);
        const int64_t e3 = c::loop_profile(3)->w.entry.size();
        check(e2 == 1 && e3 == 2, "each extra pass has its own entry table");
        check(g2 != g3, "the T=2 and T=3 gates differ (the fold depends on the depth)");
    }

    c::loop_adapter_release();
    std::printf("\n%s\n", failures ? "FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
