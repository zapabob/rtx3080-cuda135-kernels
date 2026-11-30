#include "rtx3080/cli_options.hpp"

#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int assertions = 0;

void require(bool condition, const std::string& description) {
    ++assertions;
    if (!condition) {
        throw std::runtime_error(description);
    }
}

rtx3080::CliOptions parse(std::initializer_list<const char*> args) {
    std::vector<const char*> argv{"rtx3080_kernel_suite"};
    argv.insert(argv.end(), args.begin(), args.end());
    return rtx3080::parse_cli_options(static_cast<int>(argv.size()), argv.data());
}

void reject(std::initializer_list<const char*> args, const std::string& diagnostic) {
    try {
        (void)parse(args);
    } catch (const std::invalid_argument& ex) {
        require(std::string(ex.what()).find(diagnostic) != std::string::npos,
                "Wrong argument diagnostic: " + std::string(ex.what()));
        return;
    }
    throw std::runtime_error("Expected argument rejection: " + diagnostic);
}

void check_defaults_and_actions() {
    const auto defaults = parse({});
    require(!defaults.show_help && !defaults.list_devices && !defaults.verify_only,
            "No arguments must select the benchmark action");
    require(defaults.device_index == 0 && defaults.report_path.empty(),
            "Default visible ordinal and report path changed");
    require(defaults.evo_swizzle == 8 && defaults.evo_promote == 4,
            "Default evo genome changed");
    require(defaults.only_benchmark.empty(), "Default must run the full benchmark suite");
    require(!defaults.evo_sweep, "Default must not run the multi-genome sweep");
    require(defaults.evo_repeat == 1, "Default must measure the evo benchmark once");
    require(!defaults.probe_only, "Default must not run the rate probe only");
    require(!defaults.daemon, "Default must not run the daemon loop");
    require(defaults.device_pci_bus.empty() && !defaults.list_kernels &&
            defaults.selected_kernel.empty(), "Default legacy selectors changed");
    require(parse({"--help"}).show_help, "--help must be recognized");
    require(parse({"-h"}).show_help, "-h must be recognized");
    require(parse({"--list-devices"}).list_devices, "--list-devices must be recognized");
    require(parse({"--verify-only"}).verify_only, "--verify-only must be recognized");

    // main passes char**, while tests normally pass const char**.
    char executable[] = "rtx3080_kernel_suite";
    char help[] = "--help";
    char* argv[] = {executable, help};
    require(rtx3080::parse_cli_options(2, argv).show_help, "main's argv type must work");
}

void check_values_and_supported_genomes() {
    constexpr const char* report = "C:\\work dir\\report $value & 'quoted'.json";
    const auto selected = parse({"--device", "1", "--verify-only", "--report", report,
                                 "--evo-promote", "8", "--evo-swizzle", "8"});
    require(selected.device_index == 1 && selected.verify_only, "Explicit GPU/mode lost");
    require(selected.report_path == report, "Report argument must preserve exact path bytes");
    require(selected.evo_swizzle == 8 && selected.evo_promote == 8, "Explicit genome lost");
    require(parse({"--device", "0001"}).device_index == 1, "Decimal leading zeros must work");
    require(parse({"--device", "0"}).device_index == 0, "Visible ordinal zero must work");

    const std::string maximum = std::to_string(std::numeric_limits<int>::max());
    require(parse({"--device", maximum.c_str()}).device_index == std::numeric_limits<int>::max(),
            "Largest int must parse before runtime device-count validation");
    const std::string overflow = maximum + "0";
    reject({"--device", overflow.c_str()}, "--device");

    for (const char* swizzle : {"4", "8", "16"}) {
        const auto options = parse({"--evo-swizzle", swizzle, "--evo-promote", "4"});
        require(options.evo_promote == 4, "Implemented promote=4 genome rejected");
    }
    require(parse({"--evo-promote", "8"}).evo_swizzle == 8,
            "Promote=8 must work with default swizzle=8");
    require(parse({"--only", "evo_swizzle"}).only_benchmark == "evo_swizzle",
            "--only must preserve the benchmark token");
    require(parse({"--evo-sweep"}).evo_sweep, "--evo-sweep must be recognized");
    require(parse({"--evo-sweep", "--evo-repeat", "5"}).evo_repeat == 5,
            "--evo-repeat must be accepted with --evo-sweep");
    require(parse({"--only", "evo_swizzle", "--evo-repeat", "7"}).evo_repeat == 7,
            "--evo-repeat must be accepted with the single benchmark");
    require(parse({"--kernel", "evo-swizzle", "--evo-repeat", "2"}).evo_repeat == 2,
            "Legacy evo kernel selector must allow in-process repeats");
    require(parse({"--evo-repeat", "64", "--evo-sweep"}).evo_repeat == 64,
            "Maximum repeat count must be accepted");
    reject({"--evo-repeat", "0", "--evo-sweep"}, "--evo-repeat must be between 1 and 64");
    reject({"--evo-repeat", "65", "--evo-sweep"}, "--evo-repeat must be between 1 and 64");
    reject({"--evo-repeat", "2"}, "--evo-repeat requires");
    reject({"--evo-repeat", "2", "--only", "gemm"}, "--evo-repeat requires");
    require(parse({"--probe-only", "--report", report}).probe_only,
            "--probe-only must be recognized with a report path");
    require(parse({"--daemon"}).daemon, "--daemon must be recognized");
    reject({"--daemon", "--daemon"}, "Duplicate option");
    reject({"--list-devices", "--daemon"}, "cannot be combined");
    reject({"--daemon", "--only", "gemm"}, "--daemon cannot be combined");
    reject({"--daemon", "--evo-sweep"}, "--daemon cannot be combined");
    reject({"--daemon", "--probe-only", "--report", report}, "--daemon cannot be combined");
    reject({"--daemon", "--evo-repeat", "2", "--evo-sweep"}, "--daemon cannot be combined");
    require(parse({"--device-pci", "0000:04:00.0"}).device_pci_bus == "0000:04:00.0",
            "--device-pci must be preserved");
    require(parse({"--list-kernels"}).list_kernels, "--list-kernels must be recognized");
    require(parse({"--kernel", "evo-swizzle"}).selected_kernel == "evo-swizzle",
            "--kernel must be preserved");
    require(parse({"--kernel", "evo-swizzle"}).only_benchmark.empty(),
            "--kernel must not overwrite --only");
    reject({"--kernel", "unknown-kernel"}, "Unknown kernel");
    reject({"--device-pci", "0000:04:00.0", "--device-pci", "0000:01:00.0"}, "Duplicate option");
    reject({"--list-devices", "--list-kernels"}, "cannot be combined");
    reject({"--probe-only"}, "--probe-only requires --report PATH");
    reject({"--probe-only", "--report", report, "--only", "gemm"},
           "--probe-only cannot be combined");
    reject({"--probe-only", "--report", report, "--evo-sweep"},
           "--probe-only cannot be combined");
    reject({"--list-devices", "--probe-only", "--report", report}, "cannot be combined");
    reject({"--evo-sweep", "--evo-sweep"}, "Duplicate option");
    reject({"--evo-sweep", "--evo-repeat", "2", "--evo-repeat", "3"}, "Duplicate option");
    reject({"--probe-only", "--probe-only", "--report", "probe.json"}, "Duplicate option");
    reject({"--list-devices", "--evo-sweep"}, "cannot be combined");
    reject({"--list-devices", "--evo-sweep", "--evo-repeat", "2"}, "cannot be combined");
    reject({"--probe-only", "--report", report, "--evo-sweep", "--evo-repeat", "2"},
           "--probe-only cannot be combined");
    for (const char* name : {"gemm", "memory_off", "memory_on", "warp", "w4a16", "flash",
                             "nvfp4_bridge", "nvfp4_tc", "fp16acc", "evo_swizzle", "evo_v2",
                             "ldmatrix_xor", "so8_outlier", "so8t_triality",
                             "so8t_octonion", "so8t_triple"}) {
        require(rtx3080::is_supported_benchmark_name(name), "Supported --only name rejected");
    }
    reject({"--only", "unknown_benchmark"}, "--only requires a supported benchmark name");
    reject({"--only", "EVO_SWIZZLE"}, "--only requires a supported benchmark name");
    reject({"--evo-swizzle", "4", "--evo-promote", "8"}, "requires --evo-swizzle 8");
    reject({"--evo-swizzle", "16", "--evo-promote", "8"}, "requires --evo-swizzle 8");
    reject({"--evo-swizzle", "3"}, "--evo-swizzle must be");
    reject({"--evo-swizzle", "0"}, "--evo-swizzle must be");
    reject({"--evo-promote", "0"}, "--evo-promote must be");
    reject({"--evo-promote", "5"}, "--evo-promote must be");
}

void check_malformed_arguments() {
    reject({"--unknown"}, "Unknown argument");
    reject({"benchmark"}, "Unknown argument");
    reject({"--device=1"}, "Unknown argument");
    reject({"--verify-only", "true"}, "Unknown argument");
    reject({"--help", "--unknown"}, "Unknown argument");
    reject({""}, "Unknown argument");

    for (const char* option : {"--device", "--evo-swizzle", "--evo-promote", "--evo-repeat",
                               "--report", "--only"}) {
        reject({option}, "Missing value");
        reject({option, ""}, "Missing value");
        reject({option, "--verify-only"}, "Missing value");
        reject({option, "--unknown"}, "Missing value");
        reject({option, "-h"}, "Missing value");
    }
    for (const char* option : {"--device", "--evo-swizzle", "--evo-promote", "--evo-repeat"}) {
        for (const char* value : {"-1", "-0", "+1", " 1", "1 ", "1\n", "1x",
                                  "0x10", "1.0", "1e2", "9999999999999999999999999999"}) {
            reject({option, value}, "requires a nonnegative decimal integer");
        }
    }

    reject({"--help", "-h"}, "Duplicate option");
    reject({"--list-devices", "--list-devices"}, "Duplicate option");
    reject({"--verify-only", "--verify-only"}, "Duplicate option");
    reject({"--device", "0", "--device", "1"}, "Duplicate option");
    reject({"--report", "first.json", "--report", "second.json"}, "Duplicate option");
    reject({"--evo-swizzle", "4", "--evo-swizzle", "8"}, "Duplicate option");
    reject({"--evo-promote", "4", "--evo-promote", "8"}, "Duplicate option");
    reject({"--only", "gemm", "--only", "flash"}, "Duplicate option");

    reject({"--list-devices", "--verify-only"}, "cannot be combined");
    reject({"--list-devices", "--device", "0"}, "cannot be combined");
    reject({"--list-devices", "--report", "ignored.json"}, "cannot be combined");
    reject({"--list-devices", "--evo-swizzle", "8"}, "cannot be combined");
    reject({"--list-devices", "--evo-promote", "4"}, "cannot be combined");
    reject({"--list-devices", "--only", "gemm"}, "cannot be combined");
}

void check_visible_device_bounds() {
    rtx3080::validate_device_index(0, 1);
    rtx3080::validate_device_index(1, 2);
    for (int index : {-1, 2, std::numeric_limits<int>::max()}) {
        try {
            rtx3080::validate_device_index(index, 2);
        } catch (const std::invalid_argument& ex) {
            require(std::string(ex.what()).find("out of range") != std::string::npos,
                    "Out-of-range GPU must be diagnosed");
            continue;
        }
        throw std::runtime_error("An unavailable visible ordinal was accepted");
    }
    try {
        rtx3080::validate_device_index(0, 0);
    } catch (const std::runtime_error& ex) {
        require(std::string(ex.what()).find("No CUDA devices") != std::string::npos,
                "Zero visible GPUs must be diagnosed");
        return;
    }
    throw std::runtime_error("Zero visible GPUs must fail rather than select a fallback");
}

}  // namespace

int main() {
    try {
        check_defaults_and_actions();
        check_values_and_supported_genomes();
        check_malformed_arguments();
        check_visible_device_bounds();
        std::printf("CPU-only CLI parser tests passed (%d assertions; no CUDA execution).\n", assertions);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "CLI parser test failed: %s\n", ex.what());
        return 1;
    }
}
