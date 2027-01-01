#pragma once

#include "nc_config.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/stat.h>

namespace nc {

// is_pro6000 denotes all SM 12.0 devices, including the RTX 5090.
inline bool use_pro6000_nano(const DeviceProfile& device, bool is_nano, int tp_world) {
    return device.is_pro6000 && !device.is_spark && device.sm_count == 188 && is_nano && tp_world == 1;
}

struct NanoTuneParams {
    bool pro6000 = false;

    // Legacy zero defers to NC_MX8_SB_EXC4. The PRO profile already resolved
    // the environment before reading the file, so a file zero must stay off.
    int sb_exc4_override() const { return (!pro6000 && sb_exc4 == 0) ? -1 : sb_exc4; }

    int    pca_k             = 2048;
    float  draft_temp_scale  = 0.92f;
    int    nano_copy_min_len = 6;    // R1 winning default (baked in for R2)
    int    copy_floor_lo     = 1;    // -1 = legacy (B<=4 ? cap : 0), >=0 = min(cap, copy_floor_lo)
    int    use_emp_copy_acc  = 1;    // 0 = fixed 0.62/0.76/0.84, 1 = smoothed empirical copy_len_acc/prop
    double c_dense_lo        = 18.16;
    double c_dense_hi        = 20.03;
    double c_dense_b         = 0.0;
    double c_exp_lo          = 0.260;
    double c_exp_hi          = 0.247;
    double extra_r16         = 1.2;
    double r_base_lo         = 0.85;
    double r_base_hi         = 0.78;
    double r_extra_lo        = 0.60;
    double r_extra_hi        = 0.58;
    double pca_base          = 0.16;
    double pca_rerank_2k     = 0.065;
    double pca_rerank_4k     = 0.125;
    int    alloc_b58_band    = 0;    // 1 = balanced {0,1}/{1,2}/{2,3} candidate sweep using sw_ema[d]
    int    allow_k0          = 0;    // R1 winning default (baked in for R2)
    int    force_k0          = 0;
    int    prefill_max_chunk = 8192; // 0 = weights_.rt.max_batch_tokens
    // Round 2 hot-reloadable A/B switches:
    int    graph_node_prio   = 1;    // R2 winner: 1=MoE low/main high (0=flags 0, 2=MoE high/main low)
    int    mtp_cache_repair  = 0;    // R2 no-go (default 0): 1=rebuild committed MTP KV from j=min(g,1)..c-1
    int    log_moe_stats     = 0;    // 1=log real U, cnt<=4%, W2 live-row density every 64 steps
    int    w2_lean128        = 1;    // R2 winner: 1=new lean128 W2 decode kernel, 0=legacy cur
    int    w2_qmma_ctg       = 1;    // R2 winner: 1=new QMMA W2 contiguous n_live==128 fast path
    int    gdp_tf32          = 1;    // R2 winner: 1=new GDP TF32 hoist (0 spills)
    int    gdp_overlap       = 0;    // R2 reverted (-25% live prefill; retained as no-op tune key)
    int    trace_r2_steps    = 0;    // >0: capture B=1 d=0 offline trace
    // Round 3 hot-reloadable winners / A/B switches:
    float  draft_min_p       = -1.0f; // <0 = legacy min(params.min_p, 0.002); >=0 = explicit draft min_p
    int    w1_sc2            = 1;     // R3: 1=2-bit packed uint64_t W1 scales, 0=raw 24B
    int    w1_grid_y         = 24;    // R7/R8 winner synced to live default (was 16)
    int    w2_sc4            = 1;     // R3: 1=4-bit contiguous W2 scales, 0=raw W2StripeK32.scale
    int    gdp_scan_2vt      = 1;     // R3: 1=512T 2-V-tile shared-B GDP WY scan, 0=256T 8w
    int    pf_tail_absorb    = 2048;  // R3 winner baked in: absorb final cold-prefill tail <= N tokens
    // Round 4 hot-reloadable winners / A/B switches:
    int    w1_pair_pref      = 1;     // R4: 0=base, 1=pair+pref_L2, 2=pref_L2, 3=pair
    int    pca_swz_xgrp      = 1;     // R4: 0=base, 1=swz+xgrp, 2=swz_only
    int    mx8_sb            = 1;     // R4: 0=raw MXFP8, 1=Stage B SbTileK128 (K=3072)
    int    dense_w2_sp       = 1;     // R4: 0=raw, 1=reduction-preserving sparse dense_w2 (T<=4)
    int    shared_t32_ta     = 1;     // R4: 1=Track A BF16xMXFP8 up to T<=32 (TV=0 fix), 0=legacy T>16 Track B
    int    gdp_scan_regs     = 0;     // R4 reverted default (live A/B: 94 regs -1.84% prefill GM); opt-in via cfg/env
    // Round 5 hot-reloadable winners / A/B switches:
    int    w2_sx             = 1;     // R5: 1=SMEM-staged inter_in in W2 lean128 (+T=1), 0=global __ldg
    int    bf16_p12          = 2;     // R5: 0=raw BF16, 1=12-bit SoA sep, 2=12-bit SoA fused gate+down
    int    wide_defer        = 1;     // R5: 1=defer mixer wide-residual write in prefill (-16 ms/8K)
    // Round 6 hot-reloadable winners / A/B switches:
    int    w1_npw            = 2;     // R6: 1=legacy 1n/warp, 2=2 neurons/warp (64 regs, 4 CTAs/SM)
    int    sb_m24_tc         = 1;     // R6: 1=lane-native TC for M=2..4, 0=scalar
    int    lm_m5_tc          = 1;     // R6: 1=TC for M=5 F32 (eliminates cliff), 0=scalar
    int    sh_relu2          = 1;     // R6: 1=fused clamped_relu2 into shared/dense w1 (M<=32)
    int    p12_up            = 1;     // R6: 1=bf16_p12 on routed_up_proj (3072x768), 0=raw BF16
    int    gdp_scan_pipe     = 1;     // R6: 1=cp.async pipelined GDP WY scan (89,856 B, 76 regs)
    int    gdp_wy_macro      = 0;     // R6: 0=env/default (8), >0=macro_chunks override
    int    moe_w1_ind_a      = 1;     // R6: 1=indirect A gather in QMMA W1 (skip gather kernel)
    int    nano_copy_max_k   = 3;     // R6: max copy-draft depth at B=1, within the copy window (3..6)
    // Round 7 hot-reloadable winners / A/B switches:
    int    w1_prio_hi        = 0;     // R7: 0=W1 low prio (0, matches R5), 1=W1 high prio (-5)
    int    w2_prio_hi        = 0;     // R7: 0=W2 low prio (0, matches R5), 1=W2 high prio (-5)
    int    sb_sc4            = 1;     // R7: 1=s_sc[32][96]+sc4+!any_fb uniform loop, 0=legacy n_fb loop
    int    w2_qmma_bn        = 128;   // R7: QMMA prefill W2 tile N (128 default on SM121, 64 legacy)
    int    use_rb_sw         = 0;     // R7: 1=use exact w_j-D_j & empirical cond ratio for MTP depth EMA
    // Round 8 hot-reloadable winners / A/B switches:
    int    w1_prio_r_thr     = 15;    // R8: >0 => w1_prio_hi=1 when total_rows >= w1_prio_r_thr (10-seed verified @ C=8)
    int    w1_2x4            = 1;     // R8: 1=QMMA prefill W1 2x4_int on BM=96, 0=legacy 1x8
    int    dsa_dense_fast    = 1;     // R8: 1=dense+3-pass reg radix DSA (H=4, <=12K), 0=compact+certify
    int    wide_mx8          = 0;     // R8: neutral live (-0.01% GM); keep opt-in 0 default
    int    prefill_profile   = 0;     // R8: 1=enable [pf-prof] breakdown live (0 restarts)
    int    conf_gate_mode    = 2;     // R8/R9 live winner promoted: 2=per-B entropy gate (TV=0!)
    int    conf_k0_min_b     = 99;    // R8: min concurrency B allowing K=0 (99=disabled; d=0 is sunk cost!)
    float  conf_k0_thr       = 1.45f; // R8: entropy > thr (mode 2) or p_max < thr (mode 1) => K=0
    float  conf_k2_thr       = 0.85f; // R8: entropy <= thr (mode 2) or p_max >= thr (mode 1) => K>=2
    float  conf_k3_thr       = 0.35f; // R8: entropy <= thr (mode 2) or p_max >= thr (mode 1) => K=3
    int    conf_per_b        = 1;     // R8/R9 live winner promoted: 1=per-B entropy thresholds
    float  conf_k2_b1        = 0.55f;
    float  conf_k3_b1        = 0.20f;
    float  conf_k2_b2        = 0.40f;
    float  conf_k3_b2        = 0.10f;
    float  conf_k2_b4        = 0.20f;
    float  conf_k3_b4        = -1.0f;
    float  conf_k2_b8        = -1.0f;
    float  conf_k3_b8        = -1.0f;
    int    conf_max_r        = 16;    // R8: max packed verify rows when confidence gating redistributes rows
    int    conf_log_stats    = 0;     // R8: 1=append per-step d=0 confidence stats
    // Round 9 hot-reloadable controls:
    int    graph_main_prio   = 0;     // R9 (Opus #2): 0=legacy(-5), -4..-1=3-level main prio (W1=-5, main, W2=0)
    int    graph_moe_chain_hi = 0;    // R9 (Opus #2): 1=promote dedup/router/topk to -5 with W1
    float  conf_k2_solo_b4   = 0.10f; // R9 (Astra #2): mode=4 singleton d=1 wave entropy bar at B=4..6
    float  conf_k3_solo_b2   = -1.0f; // R9 (Astra #2): mode=4 singleton d=2 wave entropy bar at B=2..3 (<0 => same as k3_b2)
    int    sb_exc4           = 1;     // R9/R10 live winner promoted (Astra #1): 1=s_exc4+s_sc4_t (-0.059 ms, t=-3.39)
    int    moe_pf_pingpong   = 0;     // R9 (Opus #4b): 1=two-stream W1/W2 ping-pong prefill cohorts
    int    moe_pf_cr         = 0;     // R9 (Opus #4b): >0 overrides prefill MoE cohort rows (e.g. 1792, 1920)
    int    moe_pf_fast_glue  = 1;     // R9 (Opus #4a): 1=48-block bucket + vec8 combine (-10.9 ms/8K)
    int    dsa_target_surv   = 5120;  // R9 (Opus #5): pilot target survivors (default 5120; test 3584)
    int    dsa_r9_fast       = 1;     // R9: 1=512t dense radix + 512t certify_reg (-8..-10 ms/8K)
    int    gdp_inv3          = 1;     // R9 (Astra #5): 1=3-col interleaved triangular inv (-1.7 ms/8K)
    // Round 10 hot-reloadable controls:
    int    gdp_trim_tri      = 1;     // R10 (Opus #5/Astra Bet 3): 1=skip upper-tri zeros in wy_prep (82 regs, 0 diffs)
    int    moe_pf_r10_fast   = 1;     // R10 (Astra Bet 5 + W2 fast128 + gy48 + A L2::256): -37 ms/8K est
    int    copy_b58_mode     = 0;     // R10 (Opus #1): 0=off, 1=B=5..8 copy-only growth, 2=B=7..8 only
    int    copy_b58_max_k    = 3;     // R10 (Opus #1): max copy depth for copy_b58_mode (2..6)
    int    copy_b58_max_r    = 20;    // R10 (Opus #1): max packed R with copy-only growth (16..24)
};

// R8 may spend extra KV headroom on confidence-driven promotion, but
// copy-only headroom never raises the configured GPU draft depth.
inline int nano_conf_cap(int max_mtp_k, bool entropy, float k2, float k3) {
    const int cap = entropy && k3 < 0.0f ? (k2 < 0.0f ? 1 : 2) : 3;
    return std::min(max_mtp_k, cap);
}

// B=1 extended copies reserve two positions and stay within one DSA region.
// Only the 188-SM profile opts into long-context copies.
inline bool nano_long_copy_fits(bool pro6000, int pos, int k, int topk, int max_seq_len) {
    const int limit = pro6000 ? (pos < topk ? std::min(topk, max_seq_len) : max_seq_len) : 2048;
    return k <= limit - pos - 2;
}

enum class NanoTuneUpdate { None, DecodeOnly, File };

struct NanoTuneState {
    NanoTuneParams params;
    const char* path = std::getenv("NC_TUNE_FILE");

    explicit NanoTuneState(bool pro6000) {
        auto& d = params;
        d.pro6000 = pro6000;
        if (pro6000) {
            auto knob = [](const char* name, int maximum = 1) {
                const char* value = std::getenv(name);
                return value ? std::clamp(std::atoi(value), 0, maximum) : 0;
            };
            d.mx8_sb       = knob("NC_MX8_SB");
            d.sb_sc4       = knob("NC_MX8_SB_SC4");
            d.sb_exc4      = knob("NC_MX8_SB_EXC4");
            d.sb_m24_tc    = knob("NC_MX8_SB_M24_TC");
            d.bf16_p12     = knob("NC_BF16_P12", 2);
            d.p12_up       = knob("NC_BF16_P12_UP");
            d.dense_w2_sp  = knob("NC_DENSE_W2_SP");
            d.sh_relu2     = knob("NC_SH_RELU2");
            d.pca_swz_xgrp = knob("NC_PCA_SWZ_XGRP", 2);
            d.lm_m5_tc     = knob("NC_LM_M5_TC");
        }
        if (const char* e = std::getenv("NC_PCA_K")) {
            d.pca_k = (std::atoi(e) <= 2048) ? 2048 : 4096;
        }
        if (const char* e = std::getenv("NC_DRAFT_TEMP_SCALE")) {
            d.draft_temp_scale = static_cast<float>(std::atof(e));
        }
        if (const char* e = std::getenv("NC_STOCH_COPY_MIN_LEN")) {
            d.nano_copy_min_len = std::max(3, std::atoi(e));
        }
        if (const char* e = std::getenv("NC_ALLOW_K0")) {
            d.allow_k0 = (std::atoi(e) != 0) ? 1 : 0;
        }
        if (const char* e = std::getenv("NC_FORCE_K0")) {
            d.force_k0 = (std::atoi(e) != 0) ? 1 : 0;
        }
        if (const char* e = std::getenv("NC_ALLOC_R_BASE")) {
            double v = std::atof(e);
            if (v > 0.0) { d.r_base_lo = v; d.r_base_hi = v; }
        }
        if (const char* e = std::getenv("NC_ALLOC_R_EXTRA")) {
            double v = std::atof(e);
            if (v > 0.0) { d.r_extra_lo = v; d.r_extra_hi = v; }
        }
    }

    NanoTuneUpdate poll(bool force_check = false) {
        const auto initial = first && params.pro6000 ? NanoTuneUpdate::DecodeOnly : NanoTuneUpdate::None;
        first = false;
        if (!path || !*path || (!force_check && (check_tick++ & 15) != 0)) return initial;

        struct stat st{};
        if (stat(path, &st) != 0) return initial;
        if (loaded && st.st_mtime == mtime.tv_sec && st.st_mtim.tv_nsec == mtime.tv_nsec) return initial;
        std::ifstream f(path);
        if (!f) return initial;

        // Tune files are incremental. Publish only after a successful read.
        NanoTuneParams p = params;
        std::string line;
        while (std::getline(f, line)) {
            size_t eq = line.find('=');
            if (eq == std::string::npos || line.empty() || line[0] == '#') continue;
            std::string k = line.substr(0, eq);
            std::string v = line.substr(eq + 1);
            auto trim = [](std::string& s) {
                while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
                while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
            };
            trim(k); trim(v);
            if (k == "pca_k") {
                int kv = std::atoi(v.c_str());
                p.pca_k = (kv <= 1024) ? 1024 : ((kv <= 2048) ? 2048 : 4096);
            }
            else if (k == "draft_temp_scale") p.draft_temp_scale = static_cast<float>(std::atof(v.c_str()));
            else if (k == "nano_copy_min_len") p.nano_copy_min_len = std::max(3, std::atoi(v.c_str()));
            else if (k == "copy_floor_lo")     p.copy_floor_lo = std::atoi(v.c_str());
            else if (k == "use_emp_copy_acc")  p.use_emp_copy_acc = std::atoi(v.c_str());
            else if (k == "c_dense_lo")        p.c_dense_lo = std::atof(v.c_str());
            else if (k == "c_dense_hi")        p.c_dense_hi = std::atof(v.c_str());
            else if (k == "c_dense_b")         p.c_dense_b = std::atof(v.c_str());
            else if (k == "c_exp_lo")          p.c_exp_lo = std::atof(v.c_str());
            else if (k == "c_exp_hi")          p.c_exp_hi = std::atof(v.c_str());
            else if (k == "extra_r16")         p.extra_r16 = std::atof(v.c_str());
            else if (k == "r_base_lo")         p.r_base_lo = std::atof(v.c_str());
            else if (k == "r_base_hi")         p.r_base_hi = std::atof(v.c_str());
            else if (k == "r_extra_lo")        p.r_extra_lo = std::atof(v.c_str());
            else if (k == "r_extra_hi")        p.r_extra_hi = std::atof(v.c_str());
            else if (k == "pca_base")          p.pca_base = std::atof(v.c_str());
            else if (k == "pca_rerank_2k")     p.pca_rerank_2k = std::atof(v.c_str());
            else if (k == "pca_rerank_4k")     p.pca_rerank_4k = std::atof(v.c_str());
            else if (k == "alloc_b58_band")    p.alloc_b58_band = std::atoi(v.c_str());
            else if (k == "allow_k0")          p.allow_k0 = std::atoi(v.c_str());
            else if (k == "force_k0")          p.force_k0 = std::atoi(v.c_str());
            else if (k == "prefill_max_chunk") p.prefill_max_chunk = std::max(0, std::atoi(v.c_str()));
            else if (k == "graph_node_prio")   p.graph_node_prio = std::max(0, std::min(2, std::atoi(v.c_str())));
            else if (k == "mtp_cache_repair")  p.mtp_cache_repair = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "log_moe_stats")     p.log_moe_stats = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w2_lean128")        p.w2_lean128 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w2_qmma_ctg")       p.w2_qmma_ctg = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_tf32")          p.gdp_tf32 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_overlap")       p.gdp_overlap = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "trace_r2_steps")    p.trace_r2_steps = std::max(0, std::atoi(v.c_str()));
            else if (k == "draft_min_p")       p.draft_min_p = static_cast<float>(std::atof(v.c_str()));
            else if (k == "w1_sc2")            p.w1_sc2 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w1_grid_y")         p.w1_grid_y = std::max(0, std::min(255, std::atoi(v.c_str())));
            else if (k == "w2_sc4")            p.w2_sc4 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_scan_2vt")      p.gdp_scan_2vt = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "pf_tail_absorb")    p.pf_tail_absorb = std::max(0, std::atoi(v.c_str()));
            else if (k == "w1_pair_pref")      p.w1_pair_pref = std::max(0, std::min(3, std::atoi(v.c_str())));
            else if (k == "pca_swz_xgrp")      p.pca_swz_xgrp = std::max(0, std::min(2, std::atoi(v.c_str())));
            else if (k == "mx8_sb")            p.mx8_sb = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "dense_w2_sp")       p.dense_w2_sp = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "shared_t32_ta")     p.shared_t32_ta = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_scan_regs")     p.gdp_scan_regs = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w2_sx")             p.w2_sx = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "bf16_p12")          p.bf16_p12 = std::max(0, std::min(2, std::atoi(v.c_str())));
            else if (k == "wide_defer")        p.wide_defer = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w1_npw")            p.w1_npw = (std::atoi(v.c_str()) == 2) ? 2 : 1;
            else if (k == "sb_m24_tc")         p.sb_m24_tc = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "lm_m5_tc")          p.lm_m5_tc = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "sh_relu2")          p.sh_relu2 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "p12_up")            p.p12_up = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_scan_pipe")     p.gdp_scan_pipe = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_wy_macro")      p.gdp_wy_macro = std::max(0, std::atoi(v.c_str()));
            else if (k == "moe_w1_ind_a")      p.moe_w1_ind_a = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "nano_copy_max_k")   p.nano_copy_max_k = std::max(3, std::min(6, std::atoi(v.c_str())));
            else if (k == "w1_prio_hi")        p.w1_prio_hi = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w2_prio_hi")        p.w2_prio_hi = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "sb_sc4")            p.sb_sc4 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w2_qmma_bn")        p.w2_qmma_bn = (std::atoi(v.c_str()) == 64) ? 64 : 128;
            else if (k == "use_rb_sw")         p.use_rb_sw = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "w1_prio_r_thr")     p.w1_prio_r_thr = std::max(0, std::atoi(v.c_str()));
            else if (k == "w1_2x4")            p.w1_2x4 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "dsa_dense_fast")    p.dsa_dense_fast = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "wide_mx8")          p.wide_mx8 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "prefill_profile")   p.prefill_profile = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "conf_gate_mode")    p.conf_gate_mode = std::max(0, std::min(4, std::atoi(v.c_str())));
            else if (k == "conf_k0_min_b")     p.conf_k0_min_b = std::max(1, std::atoi(v.c_str()));
            else if (k == "conf_k0_thr")       p.conf_k0_thr = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k2_thr")       p.conf_k2_thr = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_thr")       p.conf_k3_thr = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_per_b")        p.conf_per_b = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "conf_k2_b1")        p.conf_k2_b1 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_b1")        p.conf_k3_b1 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k2_b2")        p.conf_k2_b2 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_b2")        p.conf_k3_b2 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k2_b4")        p.conf_k2_b4 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_b4")        p.conf_k3_b4 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k2_b8")        p.conf_k2_b8 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_b8")        p.conf_k3_b8 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_max_r")        p.conf_max_r = std::max(8, std::min(32, std::atoi(v.c_str())));
            else if (k == "conf_log_stats")    p.conf_log_stats = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "graph_main_prio")   p.graph_main_prio = std::max(-5, std::min(0, std::atoi(v.c_str())));
            else if (k == "graph_moe_chain_hi") p.graph_moe_chain_hi = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "conf_k2_solo_b4")   p.conf_k2_solo_b4 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "conf_k3_solo_b2")   p.conf_k3_solo_b2 = static_cast<float>(std::atof(v.c_str()));
            else if (k == "sb_exc4")           p.sb_exc4 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "moe_pf_pingpong")   p.moe_pf_pingpong = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "moe_pf_cr")         p.moe_pf_cr = std::max(0, std::atoi(v.c_str()));
            else if (k == "moe_pf_fast_glue")  p.moe_pf_fast_glue = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "dsa_target_surv")   p.dsa_target_surv = std::max(0, std::atoi(v.c_str()));
            else if (k == "dsa_r9_fast")       p.dsa_r9_fast = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_inv3")          p.gdp_inv3 = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "gdp_trim_tri")      p.gdp_trim_tri = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "moe_pf_r10_fast")   p.moe_pf_r10_fast = (std::atoi(v.c_str()) != 0) ? 1 : 0;
            else if (k == "copy_b58_mode")     p.copy_b58_mode = std::max(0, std::min(2, std::atoi(v.c_str())));
            else if (k == "copy_b58_max_k")    p.copy_b58_max_k = std::max(1, std::min(6, std::atoi(v.c_str())));
            else if (k == "copy_b58_max_r")    p.copy_b58_max_r = std::max(16, std::min(24, std::atoi(v.c_str())));
        }
        if (f.bad()) return initial;
        params = p;
        mtime = st.st_mtim;
        loaded = true;
        return NanoTuneUpdate::File;
    }

private:
    bool first = true;
    bool loaded = false;
    unsigned check_tick = 0;
    timespec mtime{};
};

} // namespace nc
