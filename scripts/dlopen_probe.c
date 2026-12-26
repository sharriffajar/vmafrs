#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int log_level;
    unsigned n_threads;
    unsigned n_subsample;
    uint64_t cpumask;
    uint64_t gpumask;
} VmafConfiguration;

typedef struct {
    int pix_fmt;
    unsigned bpc;
    unsigned w[3], h[3];
    ptrdiff_t stride[3];
    void *data[3];
    void *ref;
    void *priv;
} VmafPicture;

typedef const char *(*fn_version)(void);
typedef int (*fn_init)(void **, VmafConfiguration);
typedef int (*fn_close)(void *);
typedef int (*fn_pic_alloc)(VmafPicture *, int, unsigned, unsigned, unsigned);
typedef int (*fn_use_feature)(void *, const char *, void *);
typedef int (*fn_read_pictures)(void *, VmafPicture *, VmafPicture *, unsigned);
typedef int (*fn_feat_pooled)(void *, const char *, int, double *, unsigned, unsigned);
typedef int (*fn_write_output)(void *, const char *, int);

static int check_proc_maps(void) {
    FILE *fp = fopen("/proc/self/maps", "r");
    if (!fp) {
        perror("fopen /proc/self/maps");
        return 1;
    }
    char line[1024];
    int found_vmafrs = 0;
    int bad_dep = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strstr(line, "libvmaf.so.3") || strstr(line, "libvmafrs_capi.so")) {
            found_vmafrs = 1;
        }
        if (strstr(line, "libstdc++") || strstr(line, "libsvm")) {
            fprintf(stderr, "FORBIDDEN dependency loaded: %s", line);
            bad_dep = 1;
        }
    }
    fclose(fp);
    if (!found_vmafrs) {
        fprintf(stderr, "error: libvmaf.so.3 not found in /proc/self/maps\n");
        return 1;
    }
    if (bad_dep) {
        return 1;
    }
    printf("maps_check: OK (libvmaf.so.3 loaded, no libstdc++/libsvm)\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *so_path = (argc > 1) ? argv[1] : "./target/release/libvmaf.so.3";
    void *h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    if (check_proc_maps() != 0) {
        dlclose(h);
        return 1;
    }

    fn_version vmaf_version = (fn_version)dlsym(h, "vmaf_version");
    fn_init vmaf_init = (fn_init)dlsym(h, "vmaf_init");
    fn_close vmaf_close = (fn_close)dlsym(h, "vmaf_close");
    fn_pic_alloc vmaf_picture_alloc = (fn_pic_alloc)dlsym(h, "vmaf_picture_alloc");
    fn_use_feature vmaf_use_feature = (fn_use_feature)dlsym(h, "vmaf_use_feature");
    fn_read_pictures vmaf_read_pictures = (fn_read_pictures)dlsym(h, "vmaf_read_pictures");
    fn_feat_pooled vmaf_feature_score_pooled = (fn_feat_pooled)dlsym(h, "vmaf_feature_score_pooled");
    fn_write_output vmaf_write_output = (fn_write_output)dlsym(h, "vmaf_write_output");

    if (!vmaf_version || !vmaf_init || !vmaf_close || !vmaf_picture_alloc ||
        !vmaf_use_feature || !vmaf_read_pictures || !vmaf_feature_score_pooled ||
        !vmaf_write_output) {
        fprintf(stderr, "error: missing required symbol(s) in %s\n", so_path);
        dlclose(h);
        return 1;
    }

    printf("vmaf_version(): %s\n", vmaf_version());

    void *ctx = NULL;
    VmafConfiguration cfg = {0, 1, 1, 0, 0};
    if (vmaf_init(&ctx, cfg) != 0 || !ctx) {
        fprintf(stderr, "vmaf_init failed\n");
        dlclose(h);
        return 1;
    }

    if (vmaf_use_feature(ctx, "psnr", NULL) != 0 ||
        vmaf_use_feature(ctx, "vmaf_integer_feature", NULL) != 0 ||
        vmaf_use_feature(ctx, "cambi", NULL) != 0) {
        fprintf(stderr, "vmaf_use_feature failed\n");
        vmaf_close(ctx);
        dlclose(h);
        return 1;
    }

    const unsigned W = 64, H = 64;
    for (unsigned idx = 0; idx < 2; ++idx) {
        VmafPicture r, d;
        memset(&r, 0, sizeof(r));
        memset(&d, 0, sizeof(d));
        if (vmaf_picture_alloc(&r, 1, 8, W, H) != 0 ||
            vmaf_picture_alloc(&d, 1, 8, W, H) != 0) {
            fprintf(stderr, "vmaf_picture_alloc failed\n");
            vmaf_close(ctx);
            dlclose(h);
            return 1;
        }
        unsigned char *ry = (unsigned char *)r.data[0];
        unsigned char *dy = (unsigned char *)d.data[0];
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                unsigned char val = (unsigned char)((x * 3 + y * 2 + idx * 5) & 0xff);
                ry[y * r.stride[0] + x] = val;
                dy[y * d.stride[0] + x] = val;
            }
        }
        if (vmaf_read_pictures(ctx, &r, &d, idx) != 0) {
            fprintf(stderr, "vmaf_read_pictures failed\n");
            vmaf_close(ctx);
            dlclose(h);
            return 1;
        }
    }
    if (vmaf_read_pictures(ctx, NULL, NULL, 0) != 0) {
        fprintf(stderr, "flush failed\n");
        vmaf_close(ctx);
        dlclose(h);
        return 1;
    }

    double psnr = 0.0, vif0 = 0.0, adm2 = 0.0, cambi = 0.0;
    if (vmaf_feature_score_pooled(ctx, "psnr_y", 2, &psnr, 0, 1) != 0 ||
        vmaf_feature_score_pooled(ctx, "VMAF_integer_feature_vif_scale0_score", 2, &vif0, 0, 1) != 0 ||
        vmaf_feature_score_pooled(ctx, "VMAF_integer_feature_adm2_score", 2, &adm2, 0, 1) != 0 ||
        vmaf_feature_score_pooled(ctx, "cambi", 2, &cambi, 0, 1) != 0) {
        fprintf(stderr, "vmaf_feature_score_pooled failed\n");
        vmaf_close(ctx);
        dlclose(h);
        return 1;
    }

    printf("probe_scores: psnr_y=%.3f vif0=%.4f adm2=%.4f cambi=%.4f\n",
           psnr, vif0, adm2, cambi);

    if (fabs(psnr - 60.0) > 1e-4 || fabs(vif0 - 1.0) > 1e-4 || fabs(adm2 - 1.0) > 1e-4) {
        fprintf(stderr, "error: unexpected identical-frame probe scores\n");
        vmaf_close(ctx);
        dlclose(h);
        return 1;
    }

    if (vmaf_write_output(ctx, "/tmp/vmafrs_probe_out.json", 2) != 0) {
        fprintf(stderr, "vmaf_write_output failed\n");
        vmaf_close(ctx);
        dlclose(h);
        return 1;
    }
    remove("/tmp/vmafrs_probe_out.json");

    vmaf_close(ctx);
    dlclose(h);
    printf("dlopen_probe: PASS\n");
    return 0;
}
