#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace rtx3080 {

enum class LogLevel : std::uint8_t {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

/// Thread-safe structured logger compliant with SOP-CPP (avoids raw std::cout logging).
class Logger {
public:
    static Logger& instance() {
        static Logger logger;
        return logger;
    }

    void set_min_level(LogLevel level) {
        std::lock_guard<std::mutex> lock(mutex_);
        min_level_ = level;
    }

    void set_log_file(const std::string& path) {
        std::lock_guard<std::mutex> lock(mutex_);
        file_stream_.open(path, std::ios::out | std::ios::app);
    }

    void log(LogLevel level, std::string_view component, std::string_view message) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (static_cast<std::uint8_t>(level) < static_cast<std::uint8_t>(min_level_)) {
            return;
        }

        const auto now = std::chrono::system_clock::now();
        const std::time_t tt = std::chrono::system_clock::to_time_t(now);
        std::tm local_tm{};
#if defined(_WIN32)
        localtime_s(&local_tm, &tt);
#else
        localtime_r(&tt, &local_tm);
#endif

        std::ostringstream oss;
        oss << "[" << std::put_time(&local_tm, "%Y-%m-%d %H:%M:%S") << "]"
            << "[" << level_to_string(level) << "]"
            << "[" << component << "] "
            << message << "\n";

        const std::string line = oss.str();
        std::fputs(line.c_str(), stderr);
        std::fflush(stderr);
        if (file_stream_.is_open()) {
            file_stream_ << line;
            file_stream_.flush();
        }
    }

private:
    Logger() = default;

    static constexpr const char* level_to_string(LogLevel level) noexcept {
        switch (level) {
            case LogLevel::Debug: return "DEBUG";
            case LogLevel::Info:  return "INFO";
            case LogLevel::Warn:  return "WARN";
            case LogLevel::Error: return "ERROR";
        }
        return "UNKNOWN";
    }

    std::mutex mutex_;
    LogLevel min_level_{LogLevel::Info};
    std::ofstream file_stream_;
};

inline void log_info(std::string_view component, std::string_view msg) {
    Logger::instance().log(LogLevel::Info, component, msg);
}

inline void log_warn(std::string_view component, std::string_view msg) {
    Logger::instance().log(LogLevel::Warn, component, msg);
}

inline void log_error(std::string_view component, std::string_view msg) {
    Logger::instance().log(LogLevel::Error, component, msg);
}

class CudaException : public std::runtime_error {
public:
    CudaException(const std::string& msg, cudaError_t code)
        : std::runtime_error(msg), code_(code) {}

    [[nodiscard]] cudaError_t code() const noexcept { return code_; }

private:
    cudaError_t code_;
};

inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
            << cudaGetErrorName(err) << " - " << cudaGetErrorString(err);
        log_error("CUDA", oss.str());
        throw CudaException(oss.str(), err);
    }
}

inline void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << "cuBLAS error at " << file << ":" << line << " (" << expr << "): status="
            << static_cast<int>(status);
        log_error("cuBLAS", oss.str());
        throw std::runtime_error(oss.str());
    }
}

#define RTX3080_CUDA_CHECK(expr) ::rtx3080::check_cuda((expr), #expr, __FILE__, __LINE__)
#define RTX3080_CUBLAS_CHECK(expr) ::rtx3080::check_cublas((expr), #expr, __FILE__, __LINE__)

/// Deterministic RAII wrapper for device memory allocations.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            RTX3080_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            const cudaError_t err = cudaFree(ptr_);
            if (err != cudaSuccess) {
                log_warn("DeviceBuffer", std::string("cudaFree failed: ") + cudaGetErrorString(err));
            }
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void copy_from_host(const T* src, std::size_t count, cudaStream_t stream = nullptr) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_from_host count exceeds capacity");
        }
        if (stream != nullptr) {
            RTX3080_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        } else {
            RTX3080_CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void copy_to_host(T* dst, std::size_t count, cudaStream_t stream = nullptr) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host count exceeds capacity");
        }
        if (stream != nullptr) {
            RTX3080_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        } else {
            RTX3080_CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void zero_async(cudaStream_t stream = nullptr) {
        if (ptr_ != nullptr && count_ > 0) {
            RTX3080_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count_ * sizeof(T), stream));
        }
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_{nullptr};
    std::size_t count_{0};
};

class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) {
        RTX3080_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    ~CudaStream() {
        if (stream_ != nullptr) {
            const cudaError_t err = cudaStreamDestroy(stream_);
            if (err != cudaSuccess) {
                log_warn("CudaStream", std::string("cudaStreamDestroy failed: ") + cudaGetErrorString(err));
            }
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

    void synchronize() const {
        RTX3080_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    cudaStream_t stream_{nullptr};
};

class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDefault) {
        RTX3080_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    ~CudaEvent() {
        if (event_ != nullptr) {
            const cudaError_t err = cudaEventDestroy(event_);
            if (err != cudaSuccess) {
                log_warn("CudaEvent", std::string("cudaEventDestroy failed: ") + cudaGetErrorString(err));
            }
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(cudaStream_t stream = nullptr) const {
        RTX3080_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const {
        RTX3080_CUDA_CHECK(cudaEventSynchronize(event_));
    }

    static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
        float ms = 0.0f;
        RTX3080_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
        return ms;
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_{nullptr};
};

class CublasHandle {
public:
    CublasHandle() {
        RTX3080_CUBLAS_CHECK(cublasCreate(&handle_));
        RTX3080_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
    }

    ~CublasHandle() {
        if (handle_ != nullptr) {
            const cublasStatus_t status = cublasDestroy(handle_);
            if (status != CUBLAS_STATUS_SUCCESS) {
                log_warn("CublasHandle", "cublasDestroy failed");
            }
        }
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    void set_stream(cudaStream_t stream) const {
        RTX3080_CUBLAS_CHECK(cublasSetStream(handle_, stream));
    }

    [[nodiscard]] cublasHandle_t get() const noexcept { return handle_; }

private:
    cublasHandle_t handle_{nullptr};
};

struct DeviceProfile {
    int device_id{0};
    std::string pci_bus_id;
    std::string name;
    int sm_major{0};
    int sm_minor{0};
    int sm_count{0};
    std::size_t global_mem_bytes{0};
    int l2_cache_bytes{0};
    int persisting_l2_max_bytes{0};
    int shared_mem_per_sm_bytes{0};
    int shared_mem_per_block_optin_bytes{0};
    int max_threads_per_sm{0};
    int runtime_version{0};
    int driver_version{0};

    [[nodiscard]] bool is_ampere_sm86() const noexcept {
        return sm_major == 8 && sm_minor == 6;
    }
};

inline DeviceProfile query_device_profile(int device_id = 0) {
    DeviceProfile profile{};
    profile.device_id = device_id;

    cudaDeviceProp prop{};
    RTX3080_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    char pci_bus_id[32]{};
    RTX3080_CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device_id));
    RTX3080_CUDA_CHECK(cudaRuntimeGetVersion(&profile.runtime_version));
    RTX3080_CUDA_CHECK(cudaDriverGetVersion(&profile.driver_version));

    profile.pci_bus_id = pci_bus_id;
    profile.name = prop.name;
    profile.sm_major = prop.major;
    profile.sm_minor = prop.minor;
    profile.sm_count = prop.multiProcessorCount;
    profile.global_mem_bytes = prop.totalGlobalMem;
    profile.l2_cache_bytes = prop.l2CacheSize;
    profile.persisting_l2_max_bytes = prop.persistingL2CacheMaxSize;
    profile.shared_mem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    profile.shared_mem_per_block_optin_bytes = static_cast<int>(prop.sharedMemPerBlockOptin);
    profile.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    return profile;
}

}  // namespace rtx3080
