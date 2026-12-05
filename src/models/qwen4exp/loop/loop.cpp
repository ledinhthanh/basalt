// src/models/qwen4exp/loop/loop.cpp - the looped adapter's configuration, schedule and fold (host only).  See
// include/basalt/models/qwen4exp/loop.hpp.
#include "basalt/models/qwen4exp/loop.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace basalt::core {
namespace {
int64_t gdn_ordinal(const ModelGeometry& g, int64_t l) { return l - l / g.qsa_interval; }
int64_t qsa_ordinal(const ModelGeometry& g, int64_t l) { return l / g.qsa_interval; }
int64_t core_qsa(const ModelGeometry& g, const LoopConfig& c) { return qsa_ordinal(g, c.core_le) - qsa_ordinal(g, c.core_lb); }
}  // namespace

namespace {
const LoopProfile kPlain;   // the plain path: no adapter, no tables
}  // namespace

const LoopProfile* loop_plain_profile() { return &kPlain; }

LoopProfile loop_host_profile(const LoopConfig& c) {
    LoopProfile p;
    p.cfg = c;
    p.valid = true;
    return p;
}

int loop_slot(int idx, const LoopConfig& c) {
    int cap = c.n_slots - 1;
    if (c.max_slot >= 0) cap = std::min(cap, c.max_slot);
    return std::max(0, std::min(idx, cap));
}

int loop_tap_pass(int64_t layer, const LoopProfile* p) {
    const LoopConfig& c = p->cfg;
    return c.on() && layer >= c.core_lb && layer < c.core_le ? c.passes - 1 : 0;
}

bool loop_runs(const ModelGeometry& g, int64_t lb, int64_t le, const LoopProfile* p) {
    const LoopConfig& c = p->cfg;
    return c.on() && lb <= c.core_lb && c.core_le <= le && le == g.n_layers;
}

int64_t loop_extra_gdn(const ModelGeometry& g, int64_t lb, int64_t le, const LoopProfile* p) {
    const LoopConfig& c = p->cfg;
    if (!loop_runs(g, lb, le, p)) return 0;
    return (c.passes - 1) * (c.core_len() - core_qsa(g, c));
}

int64_t loop_extra_qsa(const ModelGeometry& g, int64_t lb, int64_t le, const LoopProfile* p) {
    const LoopConfig& c = p->cfg;
    if (!loop_runs(g, lb, le, p)) return 0;
    return (c.passes - 1) * core_qsa(g, c);
}

int64_t loop_extra_gdn_max(const ModelGeometry& g, int64_t lb, int64_t le) {
    int64_t m = 0;
    for (const int passes : loop_loaded_passes()) {
        const LoopProfile* p = loop_profile(passes);
        if (p == nullptr) continue;
        m = std::max(m, loop_extra_gdn(g, lb, le, p));
    }
    return m;
}

bool loop_any_runs(const ModelGeometry& g, int64_t lb, int64_t le) {
    for (const int passes : loop_loaded_passes()) {
        const LoopProfile* p = loop_profile(passes);
        if (p != nullptr && loop_runs(g, lb, le, p)) return true;
    }
    return false;
}

int64_t loop_extra_qsa_max(const ModelGeometry& g, int64_t lb, int64_t le) {
    int64_t m = 0;
    for (const int passes : loop_loaded_passes()) {
        const LoopProfile* p = loop_profile(passes);
        if (p == nullptr) continue;
        m = std::max(m, loop_extra_qsa(g, lb, le, p));
    }
    return m;
}

std::vector<LoopStep> loop_schedule(const ModelGeometry& g, int64_t lb, int64_t le, const LoopProfile* p) {
    const LoopConfig& c = p->cfg;
    std::vector<LoopStep> steps;
    auto base = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        if (is_qsa_layer(g, l)) s.qsa_slot = qsa_ordinal(g, l);
        else s.gdn_slot = gdn_ordinal(g, l);
        return s;
    };
    if (!loop_runs(g, lb, le, p)) {
        for (int64_t l = lb; l < le; ++l) steps.push_back(base(l));
        return steps;
    }
    const int64_t CL = c.core_len(), cg = CL - core_qsa(g, c), cq = core_qsa(g, c);
    const auto mixer_at = [&](int64_t l) {
        return c.mixer_layers.empty() ||
               std::find(c.mixer_layers.begin(), c.mixer_layers.end(), l) != c.mixer_layers.end();
    };
    for (int64_t l = lb; l < c.core_le; ++l) {   // the prelude and core pass 0
        LoopStep s = base(l);
        if (l >= c.core_lb) s.core = (int) (l - c.core_lb);
        s.save_anchor = l == c.core_lb - 1;
        s.save_mprev = l == c.core_le - 1;
        s.materialize = s.save_anchor || s.save_mprev;
        steps.push_back(s);
    }
    for (int p = 1; p < c.passes; ++p) {
        int64_t gk = 0, qk = 0;
        for (int64_t i = 0; i < CL; ++i) {
            LoopStep s;
            s.layer = c.core_lb + i;
            s.pass = p;
            s.core = (int) i;
            if (is_qsa_layer(g, s.layer)) s.qsa_slot = g.n_qsa_layers() + (p - 1) * cq + qk++;
            else s.gdn_slot = g.n_gdn_layers() + (p - 1) * cg + gk++;
            s.entry = i == 0;
            s.lora = (int) ((p - 1) * CL + i);
            if (mixer_at(s.layer)) s.mixer = s.lora;
            s.save_mprev = i == CL - 1 && p + 1 < c.passes;
            s.materialize = s.save_mprev || (i + 1 < CL && mixer_at(s.layer + 1));
            steps.push_back(s);
        }
    }
    for (int64_t l = c.core_le; l < le; ++l) {
        LoopStep s = base(l);
        if (l < c.core_le + c.coda) s.lora = (int) ((c.passes - 1) * CL + (l - c.core_le));
        steps.push_back(s);
    }
    return steps;
}

std::vector<float> loop_fold_lora_b(const float* b, int out, int rank, const float* pd, const float* rd, double alpha) {
    std::vector<double> gate((size_t) rank, 1.0);
    for (int k = 0; k < rank; ++k) gate[(size_t) k] += (pd ? (double) pd[k] : 0.0) + (rd ? (double) rd[k] : 0.0);
    const double scale = alpha / (double) rank;
    std::vector<float> r((size_t) out * rank);
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < rank; ++k)
            r[(size_t) o * rank + k] = (float) ((double) b[(size_t) o * rank + k] * gate[(size_t) k] * scale);
    return r;
}

std::vector<float> loop_fold_gate(const float* base, const float* pass_row, const float* rem_row, int64_t n, bool tanh_it) {
    std::vector<float> r((size_t) n);
    for (int64_t j = 0; j < n; ++j) {
        const double v = (double) base[j] + (pass_row ? (double) pass_row[j] : 0.0) + (rem_row ? (double) rem_row[j] : 0.0);
        r[(size_t) j] = (float) (tanh_it ? std::tanh(v) : v);
    }
    return r;
}


namespace {
std::map<int, LoopProfile> g_profiles;   // the loaded profiles, one per depth
}  // namespace

const LoopProfile* loop_profile(int passes) {
    const auto it = g_profiles.find(passes);
    return it == g_profiles.end() ? nullptr : &it->second;
}

std::vector<int> loop_loaded_passes() {
    std::vector<int> out;
    out.reserve(g_profiles.size());
    for (const auto& [passes, p] : g_profiles) out.push_back(passes);
    return out;
}

const LoopProfile* loop_profile_deepest() {
    const LoopProfile* best = nullptr;
    for (const auto& [passes, p] : g_profiles)
        if (!best || p.cfg.passes > best->cfg.passes) best = &p;
    return best;
}

const LoopProfile* loop_profile_max() {
    const LoopProfile* p = loop_profile_deepest();
    return p != nullptr ? p : loop_plain_profile();
}

void* loop_profile_arena(int passes) {
    const LoopProfile* p = loop_profile(passes);
    return p ? p->w.arena : nullptr;
}

void loop_profile_install(int passes, LoopProfile p) {
    // the depth's old tables go back to the driver: without this a repeated load leaks them.  The caller frees
    // the old arena (it holds the CUDA context), so this stays host only.
    g_profiles.erase(passes);
    g_profiles[passes] = std::move(p);
}

}  // namespace basalt::core
