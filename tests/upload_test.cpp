// hipcc -O2 tests/upload_test.cpp -o upload-test
// Run without a card for deterministic pin failures. Pass --gpu for a real transfer check.
#include "../src/core/device.h"
#include <cassert>
#include <vector>
#include <cstring>

static int fail_at, calls, held, cleared;
static bool gpu;
static hipError_t allocate(void ** dst, size_t n, unsigned flags) {
    if (++calls == fail_at) return hipErrorOutOfMemory;
    if (gpu) {
        hipError_t rc = hipHostMalloc(dst, n, flags);
        if (rc != hipSuccess) return rc;
    } else *dst = malloc(n);
    ++held;
    return hipSuccess;
}
static hipError_t release(void * p) {
    --held;
    if (gpu) return hipHostFree(p);
    free(p);
    return hipSuccess;
}
static hipError_t clear_error() {
    ++cleared;
    return gpu ? hipGetLastError() : hipSuccess;
}
#define hipHostMalloc allocate
#define hipHostFree release
#define hipGetLastError clear_error
#include "../src/core/upload.h"
#undef hipGetLastError
#undef hipHostFree
#undef hipHostMalloc

int main(int argc, char ** argv) {
    gpu = argc == 2 && !strcmp(argv[1], "--gpu");
    for (int fail : {1, 2, 0}) {
        fail_at = fail;
        calls = held = cleared = 0;
        float * pair[2] = {};
        bool ok = g9::pin_upload_pair(pair, 8 << 20);
        assert(ok == !fail);
        assert(calls == (fail ? fail : 2));
        if (fail) {
            assert(cleared == 1 && held == 0 && !pair[0] && !pair[1]);
        } else {
            assert(cleared == 0 && held == 2 && pair[0] && pair[1] && pair[0] != pair[1]);
            for (auto p : pair) G9_CK(release(p));
            assert(held == 0);
        }
    }
    if (gpu) {
        hipStream_t stream;
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (size_t n : {1, 32767, 32768, 32769, 8388608, 8388611, 492106752}) {
            std::vector<unsigned char> src(n), out(n);
            for (size_t i = 0; i < n; ++i) src[i] = (unsigned char) (17 * i + (i >> 15));
            void * dst = nullptr;
            G9_CK(hipMalloc(&dst, n));
            g9::upload_pageable(dst, src.data(), n, stream);
            G9_CK(hipMemcpy(out.data(), dst, n, hipMemcpyDeviceToHost));
            assert(src == out);
            G9_CK(hipFree(dst));
            printf("PASS %zu bytes\n", n);
        }
        G9_CK(hipStreamDestroy(stream));
    }
    puts("PASS pin failures, cleanup and success");
}
