#pragma once

// This header deliberately has no CUDA dependencies. Command-line validation
// must finish before the executable touches the CUDA runtime.
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace rtx3080 {

struct CliOptions {
    bool show_help{false};
    bool list_devices{false};
    bool verify_only{false};
    int device_index{0};
    std::string report_path;
    int evo_swizzle{8};
    int evo_promote{4};
    // Empty means run the full suite. A name restricts execution to one benchmark,
    // which is the low-latency path used by the evolutionary tuner.
    std::string only_benchmark;
    // Run all four dispatched evo genomes in one process, avoiding four CUDA
    // context startups per population sample.
    bool evo_sweep{false};
    // Repeat the selected evo benchmark(s) inside the same CUDA process. Each
    // repeat produces its own report entry, so the tuner can collect N samples
    // without paying N context startups.
    int evo_repeat{1};
    // Run only the Tensor Core FP32-accumulate rate probe and write a small report.
    bool probe_only{false};
    // Read genome requests from stdin in one CUDA process to remove per-eval startup.
    bool daemon{false};
    // Compatibility selectors from the dual-GPU Windows line.
    std::string device_pci_bus;
    bool list_kernels{false};
    std::string selected_kernel;
};

/// Upper bound for in-process repeats; prevents an accidental runaway benchmark.
inline constexpr int kMaxEvoRepeat = 64;

inline constexpr const char* kCliUsage =
    "Usage: rtx3080_kernel_suite [options]\n"
    "\n"
    "  --help, -h             Show this help without initializing CUDA.\n"
    "  --list-devices         List visible CUDA devices and exit.\n"
    "  --device N             Select a visible CUDA device index (default: 0).\n"
    "  --verify-only          Check kernels with smaller inputs and fewer iterations.\n"
    "  --report PATH          Write a JSON report; its parent directory must exist.\n"
    "  --evo-swizzle N        Evo swizzle: 4, 8, or 16 (default: 8).\n"
    "  --evo-promote N        Evo promotion interval: 4 or 8 (default: 4).\n"
    "  --only NAME            Run one benchmark only (fast tuner path).\n"
    "  --evo-sweep            Run all four evo genomes in one process.\n"
    "  --evo-repeat N         Repeat the evo benchmark(s) N times in one process (1..64).\n"
    "  --probe-only           Run the Tensor Core rate probe only (requires --report).\n"
    "  --daemon               Read 'swizzle promote report' lines from stdin.\n"
    "  --device-pci ADDRESS   Select a CUDA device by PCI bus ID.\n"
    "  --list-kernels         List runnable kernel names and exit.\n"
    "  --kernel NAME          Run one named kernel (same token set as --only).\n"
    "\n"
    "--only names: gemm, memory_off, memory_on, warp, w4a16, flash,\n"
    "  nvfp4_bridge, nvfp4_tc, fp16acc, evo_swizzle, evo_v2, ldmatrix_xor,\n"
    "  so8_outlier, so8t_triality, so8t_octonion, so8t_triple.\n"
    "\n"
    "Both normal and --verify-only runs check numerical results.\n"
    "Supported (swizzle, promote) pairs: (4,4), (8,4), (8,8), (16,4).\n"
    "Device indices are local to this process after CUDA_VISIBLE_DEVICES filtering;\n"
    "they need not match nvidia-smi indices. --list-devices runs on its own.\n"
    "Options take separate values (for example, --device 1) and may appear once.\n";

namespace cli_detail {

inline void mark_once(bool& seen, std::string_view option) {
    if (seen) {
        throw std::invalid_argument("Duplicate option: " + std::string(option));
    }
    seen = true;
}

inline std::string_view take_value(
    int& index, int argc, const char* const* argv, std::string_view option) {
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + std::string(option));
    }
    const std::string_view value(argv[++index]);
    if (value.empty() || value.substr(0, 2) == "--" || value == "-h") {
        throw std::invalid_argument("Missing value for " + std::string(option));
    }
    return value;
}

inline int nonnegative_integer(std::string_view value, std::string_view option) {
    int result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        result < 0 || value.empty() || value.front() < '0' || value.front() > '9') {
        throw std::invalid_argument(
            std::string(option) + " requires a nonnegative decimal integer in the int range: " +
            std::string(value));
    }
    return result;
}

}  // namespace cli_detail

/// Benchmark tokens accepted by --only. Kept here so CLI validation stays CUDA-free.
inline bool is_supported_benchmark_name(const std::string_view name) noexcept {
    constexpr std::string_view kNames[] = {
        "gemm",          "memory_off",    "memory_on",     "warp",
        "w4a16",         "flash",         "nvfp4_bridge",  "nvfp4_tc",
        "fp16acc",       "evo_swizzle",   "evo_v2",        "ldmatrix_xor",
        "so8_outlier",   "so8t_triality", "so8t_octonion", "so8t_triple",
    };
    for (const std::string_view candidate : kNames) {
        if (candidate == name) {
            return true;
        }
    }
    return false;
}

/// Map legacy --kernel names onto the --only benchmark tokens.
inline std::string kernel_name_to_only(const std::string& name) {
    if (name == "memory") return "memory_off";
    if (name == "memory-l2") return "memory_on";
    if (name == "attention") return "flash";
    if (name == "nvfp4") return "nvfp4_bridge";
    if (name == "nvfp4-gemm") return "nvfp4_tc";
    if (name == "evo-swizzle") return "evo_swizzle";
    if (name == "evo-v2") return "evo_v2";
    if (name == "ldmatrix") return "ldmatrix_xor";
    if (name == "so8-nvfp4") return "so8_outlier";
    if (name == "so8t-triality") return "so8t_triality";
    if (name == "so8t-gemm") return "so8t_octonion";
    if (name == "so8t-triple") return "so8t_triple";
    return name;
}

inline CliOptions parse_cli_options(int argc, const char* const* argv) {
    CliOptions options;
    bool help_seen = false;
    bool list_seen = false;
    bool verify_seen = false;
    bool device_seen = false;
    bool report_seen = false;
    bool swizzle_seen = false;
    bool promote_seen = false;
    bool only_seen = false;
    bool sweep_seen = false;
    bool repeat_seen = false;
    bool probe_seen = false;
    bool daemon_seen = false;
    bool pci_seen = false;
    bool list_kernels_seen = false;
    bool kernel_seen = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            cli_detail::mark_once(help_seen, arg);
            options.show_help = true;
        } else if (arg == "--list-devices") {
            cli_detail::mark_once(list_seen, arg);
            options.list_devices = true;
        } else if (arg == "--verify-only") {
            cli_detail::mark_once(verify_seen, arg);
            options.verify_only = true;
        } else if (arg == "--device") {
            cli_detail::mark_once(device_seen, arg);
            options.device_index = cli_detail::nonnegative_integer(
                cli_detail::take_value(i, argc, argv, arg), arg);
        } else if (arg == "--report") {
            cli_detail::mark_once(report_seen, arg);
            options.report_path = cli_detail::take_value(i, argc, argv, arg);
        } else if (arg == "--evo-swizzle") {
            cli_detail::mark_once(swizzle_seen, arg);
            options.evo_swizzle = cli_detail::nonnegative_integer(
                cli_detail::take_value(i, argc, argv, arg), arg);
        } else if (arg == "--evo-promote") {
            cli_detail::mark_once(promote_seen, arg);
            options.evo_promote = cli_detail::nonnegative_integer(
                cli_detail::take_value(i, argc, argv, arg), arg);
        } else if (arg == "--evo-sweep") {
            cli_detail::mark_once(sweep_seen, arg);
            options.evo_sweep = true;
        } else if (arg == "--evo-repeat") {
            cli_detail::mark_once(repeat_seen, arg);
            options.evo_repeat = cli_detail::nonnegative_integer(
                cli_detail::take_value(i, argc, argv, arg), arg);
        } else if (arg == "--probe-only") {
            cli_detail::mark_once(probe_seen, arg);
            options.probe_only = true;
        } else if (arg == "--daemon") {
            cli_detail::mark_once(daemon_seen, arg);
            options.daemon = true;
        } else if (arg == "--device-pci") {
            cli_detail::mark_once(pci_seen, arg);
            options.device_pci_bus = std::string(cli_detail::take_value(i, argc, argv, arg));
        } else if (arg == "--list-kernels") {
            cli_detail::mark_once(list_kernels_seen, arg);
            options.list_kernels = true;
        } else if (arg == "--kernel") {
            cli_detail::mark_once(kernel_seen, arg);
            options.selected_kernel = std::string(cli_detail::take_value(i, argc, argv, arg));
        } else if (arg == "--only") {
            cli_detail::mark_once(only_seen, arg);
            options.only_benchmark = std::string(cli_detail::take_value(i, argc, argv, arg));
            if (!is_supported_benchmark_name(options.only_benchmark)) {
                throw std::invalid_argument(
                    "--only requires a supported benchmark name: " + options.only_benchmark);
            }
        } else {
            throw std::invalid_argument("Unknown argument: " + std::string(arg));
        }
    }

    if (options.evo_swizzle != 4 && options.evo_swizzle != 8 && options.evo_swizzle != 16) {
        throw std::invalid_argument("--evo-swizzle must be 4, 8, or 16");
    }
    if (options.evo_promote != 4 && options.evo_promote != 8) {
        throw std::invalid_argument("--evo-promote must be 4 or 8");
    }
    // The kernel dispatcher otherwise silently substitutes a different genome.
    if (options.evo_promote == 8 && options.evo_swizzle != 8) {
        throw std::invalid_argument("--evo-promote 8 requires --evo-swizzle 8");
    }
    if (options.evo_repeat < 1 || options.evo_repeat > kMaxEvoRepeat) {
        throw std::invalid_argument("--evo-repeat must be between 1 and 64");
    }
    const bool repeats_evo_benchmark =
        options.evo_sweep || options.only_benchmark == "evo_swizzle" ||
        kernel_name_to_only(options.selected_kernel) == "evo_swizzle";
    if (options.evo_repeat > 1 && !repeats_evo_benchmark) {
        throw std::invalid_argument(
            "--evo-repeat requires --evo-sweep or --only/--kernel evo_swizzle");
    }
    if (options.list_devices &&
        (verify_seen || device_seen || report_seen || swizzle_seen || promote_seen || only_seen ||
         sweep_seen || repeat_seen || probe_seen || pci_seen || list_kernels_seen || kernel_seen ||
         daemon_seen)) {
        throw std::invalid_argument("--list-devices cannot be combined with benchmark options");
    }
    if (!options.selected_kernel.empty() &&
        !is_supported_benchmark_name(kernel_name_to_only(options.selected_kernel))) {
        throw std::invalid_argument("Unknown kernel: " + options.selected_kernel);
    }
    if (options.daemon && repeat_seen) {
        throw std::invalid_argument("--daemon cannot be combined with --evo-repeat");
    }
    if (options.daemon &&
        (options.probe_only || !options.only_benchmark.empty() ||
         !options.selected_kernel.empty() || options.evo_sweep)) {
        throw std::invalid_argument("--daemon cannot be combined with benchmark selectors");
    }
    if (options.probe_only && options.report_path.empty()) {
        throw std::invalid_argument("--probe-only requires --report PATH");
    }
    if (options.probe_only &&
        (!options.only_benchmark.empty() || options.evo_sweep || repeat_seen)) {
        throw std::invalid_argument(
            "--probe-only cannot be combined with --only, --evo-sweep or --evo-repeat");
    }
    return options;
}

inline void validate_device_index(int device_index, int visible_device_count) {
    if (visible_device_count <= 0) {
        throw std::runtime_error("No CUDA devices are visible to this process");
    }
    if (device_index < 0 || device_index >= visible_device_count) {
        throw std::invalid_argument(
            "Visible CUDA device index " + std::to_string(device_index) +
            " is out of range (0.." + std::to_string(visible_device_count - 1) +
            "). Use --list-devices; indices follow CUDA_VISIBLE_DEVICES.");
    }
}

}  // namespace rtx3080
