// Copyright(c) Microsoft Corporation.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <tuple>

#include "cudnn_config.h"

namespace cudnn_test {
/**
 * @brief Generation of cudnn functions' params and run the benchmark of this function
 *
 * @tparam T1 the type of TensorDescriptor
 * @tparam T2 the type of ConvolutionDescriptor
 */
template <typename T1, typename T2> class CudnnFunction : public CudnnConfig {
  protected:
    cudnnHandle_t cudnn_handle = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    TensorDescriptorNd<T1> x_desc_;
    FilterDescriptorNd<T1> w_desc_;
    ConvolutionDescriptor<T2> conv_desc_;
    TensorDescriptorNd<T1> h_desc_;
    size_t fwd_workspace_size_ = 0;
    void *fwd_workspace_ = nullptr;
    T1 *x = nullptr, *filter = nullptr, *h = nullptr;
    const float alpha_ = 1.f;
    const float beta_ = 0.f;

    /**
     * @brief Malloc cuda memory and fill in value for data params used in the cudnn function
     */
    void prepare_input();
    /**
     * @brief Generate some params used in the cudnn function
     */
    void prepare_for_function();
    /**
     * @brief Get and set convolution algorithm and workspace size used in cudnn convolution functions
     */
    virtual void get_workspace_size() {}
    /**
     * @brief launch the kernel/function
     */
    virtual void kernel_entry() {}
    /**
     * @brief Find the best algorithm for cudnn convolution functions
     */
    virtual void find_best_algo() {}

  public:
    /**
     * @brief Construct a new Cudnn Function object according to a CudnnConfig object, including initialization for
     * cudnn handle and curand
     *
     * @param config a CudnnConfig object including configuration of the params to the cudnn function
     */
    CudnnFunction(CudnnConfig &config) : CudnnConfig(config) {
        // Init cudnn handle and device
        cudnn_handle_init(&this->cudnn_handle);
    }
    /**
     * @brief Destroy the Cudnn Function object, including free cuda memory and handle of cudnn and curand
     */
    virtual ~CudnnFunction() {
        // free context and memory without throwing during stack unwinding
        if (stream_ != nullptr) {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream_, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
                cudaGraph_t abandoned = nullptr;
                cudaStreamEndCapture(stream_, &abandoned);
                if (abandoned != nullptr) {
                    cudaGraphDestroy(abandoned);
                }
            }
            cudaStreamSynchronize(stream_);
        }
        if (graph_exec_ != nullptr) {
            cudaGraphExecDestroy(graph_exec_);
        }
        if (graph_ != nullptr) {
            cudaGraphDestroy(graph_);
        }
        if (stream_ != nullptr) {
            if (this->cudnn_handle != nullptr) {
                cudnnSetStream(this->cudnn_handle, nullptr);
            }
            cudaStreamDestroy(stream_);
        }
        cudaFree(fwd_workspace_);
        cudaFree(x);
        cudaFree(filter);
        cudaFree(h);
        if (this->cudnn_handle != nullptr) {
            cudnnDestroy(this->cudnn_handle);
        }
    }
    /**
     * @brief The main procedure for cudnn function test, including warmup, function test and time measurement
     */
    void benchmark();
};

/**
 * @brief Generate some params used in the cudnn function
 */
template <typename T1, typename T2> void CudnnFunction<T1, T2>::prepare_for_function() {
    // Generate descriptor
    conv_desc_ =
        ConvolutionDescriptor<T2>(get_array_length(), get_padA(), get_filter_strideA(), get_dilationA(), get_mode());
    x_desc_ = TensorDescriptorNd<T1>(get_input_dims(), get_input_stride());
    w_desc_ = FilterDescriptorNd<T1>(get_filter_dims());
    h_desc_ = TensorDescriptorNd<T1>(get_output_dims(), get_output_stride());

    // Set Convolution MathType
    cudnnMathType_t algo = get_use_tensor_op() ? CUDNN_TENSOR_OP_MATH : CUDNN_DEFAULT_MATH;
    CHECK_CUDNN_ERROR(cudnnSetConvolutionMathType(conv_desc_.desc(), algo));
    if (this->auto_algo_) {
        find_best_algo();
    }
    // Set convolution algorithm and workspace size
    this->get_workspace_size();
    CUDA_SAFE_CALL(cudaFree(fwd_workspace_));
    fwd_workspace_ = nullptr;
    if (this->fwd_workspace_size_ > 0) {
        CUDA_SAFE_CALL(cudaMalloc(&fwd_workspace_, this->fwd_workspace_size_));
        CUDA_SAFE_CALL(cudaMemset(fwd_workspace_, 0, this->fwd_workspace_size_));
    }
}
/**
 * @brief Malloc cuda memory and fill in value for data params used in the cudnn function
 */
template <typename T1, typename T2> void CudnnFunction<T1, T2>::prepare_input() {
    // Allocate memory for filter data
    rand<T1>(&filter, get_filter_dims(), random_seed);
    // Allocate memory for input data
    rand<T1>(&x, get_input_dims(), random_seed);
    // Allocate memory for output data
    rand<T1>(&h, get_output_dims(), random_seed);
}
/**
 * @brief The main procedure for cudnn function test, including warmup, function test and time measurement
 */
template <typename T1, typename T2> void CudnnFunction<T1, T2>::benchmark() {
    // Prepare some Prerequisites for function running
    prepare_for_function();
    // Allocate memory and fill with data of input and output tensor
    prepare_input();

    if (get_cuda_graph()) {
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CHECK_CUDNN_ERROR(cudnnSetStream(this->cudnn_handle, stream_));
    }

    // Warm up
    const int warmup_steps = get_cuda_graph() ? std::max(warm_up, 1) : warm_up;
    for (int i = 0; i < warmup_steps; ++i) {
        for (int j = 0; j < num_in_step; j++) {
            kernel_entry();
        }
    }
    CUDA_SAFE_CALL(get_cuda_graph() ? cudaStreamSynchronize(stream_) : cudaDeviceSynchronize());

    if (get_cuda_graph()) {
        CUDA_SAFE_CALL(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        kernel_entry();
        CUDA_SAFE_CALL(cudaStreamEndCapture(stream_, &graph_));
        size_t graph_nodes = 0;
        CUDA_SAFE_CALL(cudaGraphGetNodes(graph_, nullptr, &graph_nodes));
        if (graph_nodes == 0) {
            throw std::runtime_error(get_name() + ": captured empty CUDA Graph");
        }
#if CUDART_VERSION >= 12000
        CUDA_SAFE_CALL(cudaGraphInstantiate(&graph_exec_, graph_, 0));
#else
        CUDA_SAFE_CALL(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
#endif
        CUDA_SAFE_CALL(cudaGraphLaunch(graph_exec_, stream_));
        CUDA_SAFE_CALL(cudaStreamSynchronize(stream_));
    }

    // Prepare some varibles for time measurement
    std::vector<float> iteration_time;
    // Benchmark in range of steps
    for (int i_ = 0; i_ < num_test; i_++) {
        // Collect time within each step, including #num_in_step times function invoking
        auto start = std::chrono::high_resolution_clock::now();
        if (get_cuda_graph()) {
            for (int j = 0; j < num_in_step; j++) {
                CUDA_SAFE_CALL(cudaGraphLaunch(graph_exec_, stream_));
            }
            CUDA_SAFE_CALL(cudaStreamSynchronize(stream_));
        } else {
            for (int j = 0; j < num_in_step; j++) {
                kernel_entry();
            }
            CUDA_SAFE_CALL(cudaDeviceSynchronize());
        }
        auto end = std::chrono::high_resolution_clock::now();

        // Convert step time to single function duration and update min and max duration
        float i = static_cast<float>(std::chrono::duration<double, std::milli>(end - start).count() / num_in_step);
        iteration_time.emplace_back(i);
    }

    cudnnDataType_t resolved_input_type;
    cudnnDataType_t resolved_conv_type;
    get_tensor_type<T1>(resolved_input_type);
    get_tensor_type<T2>(resolved_conv_type);

    int input_type = static_cast<int>(resolved_input_type);
    int conv_type = static_cast<int>(resolved_conv_type);

    // Output results
    std::cout << "[function config]: " << this->get_function_str() << std::endl;
    std::cout << "[resolved_types]: inputType=" << input_type << ",convType=" << conv_type << std::endl;
    if (get_cuda_graph()) {
        std::cout << "[cuda_graph]: 1" << std::endl;
    }
    std::cout << "[raw_data]: ";
    for (int i = 0; i < iteration_time.size(); i++) {
        std::cout << iteration_time[i] << ",";
    }
    std::cout << std::endl;
}
} // namespace cudnn_test
