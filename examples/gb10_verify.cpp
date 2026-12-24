// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2026 Aman Bhawsar. All rights reserved.
// Dual-licensed: GNU AGPL-3.0 (open source, copyleft) OR a commercial license from the author.
//
// gb10_verify.cpp — on-target TensorRT 10.x native engine builder + CUDA-event latency benchmark.
// Closes the hardware-only open items O4 (engine build + p50/p99 ms) and is the harness into which the
// ground-truth mAP@50:95 (O1/O6) and OSNet Rank-1 (O5) evaluators plug once real data is on the device.
//
// !!! UNVERIFIED-ON-TARGET — NOT compiled or run in this repo's CI/sandbox (no TensorRT / CUDA / GB10 here).
//     It is a REFERENCE to review and compile on YOUR NVIDIA device (aarch64 GB10 / Jetson, TRT 10.x, CUDA).
//     The pure-Python edge-optimize-onnx package needs none of this; this file is a deployment aid only.
//
// Build on target:
//   g++ -O3 -std=c++17 examples/gb10_verify.cpp \
//       -I/usr/local/cuda/include -L/usr/local/cuda/lib64 \
//       -lnvinfer -lnvonnxparser -lcudart -o gb10_verify
// Run (O4 — build the sanitized INT8 ONNX into an engine and time it):
//   ./gb10_verify yolo11m_trt_int8.onnx yolo11m_trt_int8.engine int8
//   # compare printed GPU p50 ms vs the FP16 engine (build the same model with the 'fp16' arg)

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t err = (call);                                                 \
    if (err != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error at %s:%d -> %s\n",                   \
                     __FILE__, __LINE__, cudaGetErrorString(err));            \
        std::exit(EXIT_FAILURE);                                              \
    }                                                                         \
} while (0)

class TRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::printf("[TRT] %s\n", msg);
    }
};

struct EngineBenchmarkResult { bool build_success; size_t engine_bytes; float p50_ms; float p99_ms; };

EngineBenchmarkResult build_and_benchmark_trt_onnx(
        const std::string& onnx_path, const std::string& engine_out_path,
        bool enable_int8, bool enable_fp16, int warmup_iters = 50, int bench_iters = 200) {
    TRTLogger logger;
    EngineBenchmarkResult res{false, 0, -1.0f, -1.0f};
    auto builder = nvinfer1::createInferBuilder(logger);
    if (!builder) return res;
    auto network = builder->createNetworkV2(0U);          // TRT 10.x: explicit batch is default
    auto parser  = nvonnxparser::createParser(*network, logger);
    if (!parser->parseFromFile(onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::fprintf(stderr, "[O4 FAIL] TensorRT rejected ONNX: %s\n", onnx_path.c_str());
        delete parser; delete network; delete builder; return res;
    }
    auto config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    if (enable_int8) config->setFlag(nvinfer1::BuilderFlag::kINT8);
    if (enable_fp16) config->setFlag(nvinfer1::BuilderFlag::kFP16);
    nvinfer1::IHostMemory* serialized = builder->buildSerializedNetwork(*network, *config);
    if (!serialized) {
        std::fprintf(stderr, "[O4 FAIL] Engine serialization failed: %s\n", onnx_path.c_str());
        delete config; delete parser; delete network; delete builder; return res;
    }
    res.build_success = true; res.engine_bytes = serialized->size();
    std::ofstream ofs(engine_out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(serialized->data()), serialized->size()); ofs.close();

    auto runtime = nvinfer1::createInferRuntime(logger);
    auto engine  = runtime->deserializeCudaEngine(serialized->data(), serialized->size());
    auto context = engine->createExecutionContext();
    int nb_io = engine->getNbIOTensors();
    std::vector<void*> device_ptrs(nb_io, nullptr);
    for (int i = 0; i < nb_io; ++i) {
        const char* name = engine->getIOTensorName(i);
        auto dims = engine->getTensorShape(name);
        size_t vol = 1;
        for (int d = 0; d < dims.nbDims; ++d) vol *= (dims.d[d] > 0) ? (size_t)dims.d[d] : 1ULL;
        auto dtype = engine->getTensorDataType(name);
        size_t eb = (dtype == nvinfer1::DataType::kHALF) ? 2 : (dtype == nvinfer1::DataType::kINT8) ? 1 : 4;
        CUDA_CHECK(cudaMalloc(&device_ptrs[i], vol * eb));
        CUDA_CHECK(cudaMemset(device_ptrs[i], 0, vol * eb));
        context->setTensorAddress(name, device_ptrs[i]);
    }
    cudaStream_t stream; cudaEvent_t start_ev, stop_ev;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&start_ev)); CUDA_CHECK(cudaEventCreate(&stop_ev));
    for (int w = 0; w < warmup_iters; ++w) context->enqueueV3(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> lat(bench_iters, 0.0f);
    for (int it = 0; it < bench_iters; ++it) {
        CUDA_CHECK(cudaEventRecord(start_ev, stream));
        context->enqueueV3(stream);
        CUDA_CHECK(cudaEventRecord(stop_ev, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        CUDA_CHECK(cudaEventElapsedTime(&lat[it], start_ev, stop_ev));
    }
    std::sort(lat.begin(), lat.end());                    // exact order-statistic p50 / p99
    res.p50_ms = 0.5f * (lat[bench_iters/2 - 1] + lat[bench_iters/2]);
    res.p99_ms = lat[(size_t)(0.99 * (bench_iters - 1))];
    for (void* p : device_ptrs) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaEventDestroy(start_ev)); CUDA_CHECK(cudaEventDestroy(stop_ev));
    CUDA_CHECK(cudaStreamDestroy(stream));
    delete context; delete engine; delete runtime; delete serialized;
    delete config; delete parser; delete network; delete builder;
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("Usage: %s <sanitized.onnx> <out.engine> [int8|fp16]\n", argv[0]);
        return 0;
    }
    bool use_int8 = (argc >= 4 && std::string(argv[3]) == "int8");
    auto res = build_and_benchmark_trt_onnx(argv[1], argv[2], use_int8, !use_int8);
    if (res.build_success)
        std::printf("[O4 CLOSED] Engine built: %.2f MB | GPU p50 = %.3f ms | p99 = %.3f ms\n",
                    res.engine_bytes / (1024.0 * 1024.0), res.p50_ms, res.p99_ms);
    return res.build_success ? 0 : 1;
}
