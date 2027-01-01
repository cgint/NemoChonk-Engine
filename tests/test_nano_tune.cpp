#include "nc_nano_tune.h"

#include <cassert>
#include <cstdio>
#include <unistd.h>
#include <fcntl.h>

using namespace nc;

static void test_profile() {
    DeviceProfile d{};
    d.is_pro6000 = true;
    d.sm_count = 188;
    assert(use_pro6000_nano(d, true, 1));
    assert(!use_pro6000_nano(d, false, 1)); // Flash
    assert(!use_pro6000_nano(d, true, 2));
    d.sm_count = 170; // RTX 5090
    assert(!use_pro6000_nano(d, true, 1));
    d.sm_count = 188;
    d.is_spark = true;
    assert(!use_pro6000_nano(d, true, 1));
    d.is_spark = false;
    d.is_pro6000 = false;
    assert(!use_pro6000_nano(d, true, 1));
}

static void check_decode(const NanoTuneParams& p, int enabled, int p12, int swizzle) {
    assert(p.mx8_sb == enabled && p.sb_sc4 == enabled && p.sb_exc4 == enabled);
    assert(p.sb_m24_tc == enabled && p.bf16_p12 == p12 && p.p12_up == enabled);
    assert(p.dense_w2_sp == enabled && p.sh_relu2 == enabled);
    assert(p.pca_swz_xgrp == swizzle && p.lm_m5_tc == enabled);
}

static void test_defaults_and_env() {
    unsetenv("NC_TUNE_FILE");
    const struct {
        const char* name;
        int NanoTuneParams::*field;
    } knobs[] = {
        {"NC_MX8_SB",        &NanoTuneParams::mx8_sb},
        {"NC_MX8_SB_SC4",    &NanoTuneParams::sb_sc4},
        {"NC_MX8_SB_EXC4",   &NanoTuneParams::sb_exc4},
        {"NC_MX8_SB_M24_TC", &NanoTuneParams::sb_m24_tc},
        {"NC_BF16_P12",      &NanoTuneParams::bf16_p12},
        {"NC_BF16_P12_UP",   &NanoTuneParams::p12_up},
        {"NC_DENSE_W2_SP",   &NanoTuneParams::dense_w2_sp},
        {"NC_SH_RELU2",      &NanoTuneParams::sh_relu2},
        {"NC_PCA_SWZ_XGRP",  &NanoTuneParams::pca_swz_xgrp},
        {"NC_LM_M5_TC",      &NanoTuneParams::lm_m5_tc},
    };
    for (auto k : knobs) unsetenv(k.name);
    NanoTuneState legacy(false);
    assert(legacy.poll() == NanoTuneUpdate::None);
    check_decode(legacy.params, 1, 2, 1);

    // Decode-only publication must leave the GDP, MoE and device W2 selectors alone.
    setenv("NC_GDP_INV3", "0", 1);
    setenv("NC_MOE_PF_FAST_GLUE", "0", 1);
    setenv("NC_MOE_W2_QMMA_BN", "64", 1);
    NanoTuneState base(true);
    assert(base.poll() == NanoTuneUpdate::DecodeOnly);
    check_decode(base.params, 0, 0, 0);
    assert(base.params.sb_exc4_override() == 0);
    assert(base.poll() == NanoTuneUpdate::None);

    for (auto k : knobs) {
        setenv(k.name, "1", 1);
        NanoTuneState one(true);
        assert(one.poll() == NanoTuneUpdate::DecodeOnly);
        for (auto other : knobs) assert(one.params.*other.field == (k.field == other.field));
        unsetenv(k.name);
    }
    for (auto k : knobs) setenv(k.name, "1", 1);
    setenv("NC_BF16_P12", "2", 1);
    setenv("NC_PCA_SWZ_XGRP", "2", 1);
    NanoTuneState env(true);
    assert(env.poll() == NanoTuneUpdate::DecodeOnly);
    check_decode(env.params, 1, 2, 2);
    assert(env.params.sb_exc4_override() == 1);
    for (auto k : knobs) unsetenv(k.name);
}

// Use distinct timestamps even on filesystems with coarse mtime resolution.
static void write_tune(const char* path, const char* contents, time_t stamp) {
    std::ofstream out(path);
    out << contents;
    out.close();
    assert(out);
    const timespec times[] = {{stamp, 0}, {stamp, 0}};
    assert(utimensat(AT_FDCWD, path, times, 0) == 0);
}

static void test_file_and_reload() {
    char path[] = "nano-tune-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    setenv("NC_TUNE_FILE", path, 1);
    setenv("NC_MX8_SB_EXC4", "1", 1);
    setenv("NC_MX8_SB", "1", 1);
    setenv("NC_BF16_P12", "2", 1);
    write_tune(path, "sb_exc4 = 0\r\ndsa_dense_fast=0\nbf16_p12=0\n", 1);
    NanoTuneState tune(true);
    assert(tune.poll(true) == NanoTuneUpdate::File);
    const auto& p = tune.params;
    assert(p.sb_exc4 == 0 && p.sb_exc4_override() == 0);
    assert(p.dsa_dense_fast == 0 && p.bf16_p12 == 0);
    assert(p.mx8_sb == 1 && p.dense_w2_sp == 0);
    assert(tune.poll(true) == NanoTuneUpdate::None);
    NanoTuneState legacy(false);
    assert(legacy.poll() == NanoTuneUpdate::File);
    assert(legacy.params.sb_exc4_override() == -1); // legacy zero defers to env
    assert(legacy.params.dense_w2_sp == 1);

    write_tune(path, "sb_exc4=1\nmx8_sb=0\ndsa_dense_fast=1\n", 2);
    assert(tune.poll(true) == NanoTuneUpdate::File);
    assert(p.sb_exc4_override() == 1 && p.mx8_sb == 0 && p.dsa_dense_fast == 1);
    write_tune(path, "sb_exc4=0\ndsa_dense_fast=0\n", 3);
    int updates = 0;
    for (int i = 0; i < 16; ++i) updates += tune.poll() == NanoTuneUpdate::File;
    assert(updates == 1 && p.sb_exc4_override() == 0 && p.dsa_dense_fast == 0);
    assert(p.mx8_sb == 0); // Missing keys retain the previous value on reload.
    write_tune(path, "mx8_sb=1\nsb_sc4=1\nsb_exc4=1\nsb_m24_tc=1\nbf16_p12=2\n"
                     "p12_up=1\ndense_w2_sp=1\nsh_relu2=1\npca_swz_xgrp=2\nlm_m5_tc=1\n", 4);
    assert(tune.poll(true) == NanoTuneUpdate::File);
    check_decode(p, 1, 2, 2);
    write_tune(path, "mx8_sb=0\nsb_sc4=0\nsb_exc4=0\nsb_m24_tc=0\nbf16_p12=0\n"
                     "p12_up=0\ndense_w2_sp=0\nsh_relu2=0\npca_swz_xgrp=0\nlm_m5_tc=0\n", 5);
    assert(tune.poll(true) == NanoTuneUpdate::File);
    check_decode(p, 0, 0, 0);
    assert(std::remove(path) == 0);
    assert(tune.poll(true) == NanoTuneUpdate::None);
    NanoTuneState missing(true);
    assert(missing.poll(true) == NanoTuneUpdate::DecodeOnly);
}

int main() {
    test_profile();
    test_defaults_and_env();
    test_file_and_reload();
    std::puts("PASS test_nano_tune");
}
