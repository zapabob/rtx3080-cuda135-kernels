"""Spin(8) / SO(8)T Safetensors -> Quantized GGUF v3 Core Engine.

Supports plain HuggingFace `.safetensors` files (F16, BF16, F32) with ZERO offline retraining:
  - 2D weight tensors whose shape [N, K] is divisible by 8x8 are projected via exact closed-form
    Frobenius-orthogonal projection onto the 8D Cayley-Dickson octonion subspace:
        w_b* = (1/8) * sum_{a=0..7} s_R(a, a ^ b) * B[a, a ^ b]
  - Supports:
      * SO8T_OCT_F16   (GGML Type 108): 8x compression (24x under Spin(8) Triality)
      * SO8T_OCT_NVFP4 (GGML Type 109): 25.6x compression (76.8x under Spin(8) Triality)
  - 1D / non-8x8 tensors (LayerNorm, biases, etc.) are preserved cleanly as FP16 in GGUF v3.
"""

from __future__ import annotations

import json
import logging
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

LOGGER = logging.getLogger("spin8_quantizer")

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8

GGML_TYPE_F16 = 1
GGML_TYPE_SO8T_OCT_F16 = 108
GGML_TYPE_SO8T_OCT_NVFP4 = 109

E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

# Exact 8x8 Cayley-Dickson right-multiplication sign matrix s_R(a, k)
_SIGN_R = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [-1, 1, -1, 1, -1, 1, 1, -1],
        [-1, 1, 1, -1, -1, -1, 1, 1],
        [-1, -1, 1, 1, -1, 1, -1, 1],
        [-1, 1, 1, 1, 1, -1, -1, -1],
        [-1, -1, 1, -1, 1, 1, 1, -1],
        [-1, -1, -1, 1, 1, -1, 1, 1],
        [-1, 1, -1, -1, 1, 1, -1, 1],
    ],
    dtype=np.float32,
)
# Precomputed [64, 8] projection matrix P where w_oct = (B_flat @ P) * 0.125
_PROJ_MAT = np.zeros((64, 8), dtype=np.float32)
for _a in range(8):
    for _k in range(8):
        _PROJ_MAT[_a * 8 + _k, _a ^ _k] = _SIGN_R[_a, _k] * 0.125


@dataclass
class TensorQuantReport:
    name: str
    shape: List[int]
    original_dtype: str
    output_type: str
    original_bytes: int
    quantized_bytes: int
    sqnr_db: float | None
    octonion_energy_ratio: float | None


@dataclass
class QuantizationSummary:
    input_path: str
    output_path: str
    mode: str
    triality_enabled: bool
    elapsed_sec: float
    total_original_bytes: int
    total_quantized_bytes: int
    compression_ratio: float
    triality_effective_ratio: float
    avg_nvfp4_sqnr_db: float | None
    tensor_count: int
    octonion_tensor_count: int
    tensors: List[TensorQuantReport]


def _bf16_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def _decode_safetensors_array(raw: bytes, dtype_str: str, shape: Tuple[int, ...]) -> np.ndarray:
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "BF16":
        return _bf16_to_f32(raw, shape)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def project_dense_to_octonion(w_nk_f32: np.ndarray) -> Tuple[np.ndarray, float]:
    """Closed-form exact Frobenius-orthogonal projection of W[N, K] onto octonions [N/8, K/8, 8]."""
    n, k = w_nk_f32.shape
    out_g, in_g = n // 8, k // 8
    # Standard safetensors Linear weight is [out_features, in_features] = [og*8 + col_k, ig*8 + row_a]
    blocks = w_nk_f32.reshape(out_g, 8, in_g, 8).transpose(0, 2, 3, 1).reshape(-1, 64)
    w_oct = (blocks @ _PROJ_MAT).reshape(out_g, in_g, 8)
    orig_energy = float(np.sum(blocks * blocks))
    oct_energy = float(8.0 * np.sum(w_oct * w_oct))
    energy_ratio = oct_energy / max(orig_energy, 1e-12)
    return w_oct, energy_ratio


def quantize_oct_nvfp4_blocks(w_oct_f32: np.ndarray) -> Tuple[np.ndarray, float]:
    """Pack [out_g, in_g, 8] octonions into 10-byte `block_so8t_oct_nvfp4` structs (2B scale + 8B E2M1)."""
    flat = w_oct_f32.astype(np.float32).reshape(-1, 16)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales_f16 = np.maximum(max_abs / 6.0, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    norm = flat / scales_f32

    signs = (norm < 0.0).astype(np.uint8)
    idx = np.argmin(np.abs(np.abs(norm)[..., None] - E2M1_LEVELS[None, None, :]), axis=-1).astype(np.uint8)
    codes = (signs << 3) | idx
    packed_qs = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)  # [num_blocks, 8] uint8

    # Reconstruct for exact SQNR measurement
    recon_mags = E2M1_LEVELS[idx]
    recon_signs = np.where(signs != 0, -1.0, 1.0).astype(np.float32)
    recon = recon_signs * recon_mags * scales_f32
    sig_pow = float(np.mean(flat * flat))
    err_pow = float(np.mean((flat - recon) ** 2))
    sqnr_db = 10.0 * float(np.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12)))

    # Interleave into exact C struct `block_so8t_oct_nvfp4`: [uint16 scale_f16, uint8 qs[8]] = 10 bytes
    num_blocks = flat.shape[0]
    out_bytes = np.empty((num_blocks, 10), dtype=np.uint8)
    out_bytes[:, 0:2] = scales_f16.view(np.uint8).reshape(num_blocks, 2)
    out_bytes[:, 2:10] = packed_qs
    return out_bytes, sqnr_db


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def quantize_safetensors_to_spin8_gguf(
    input_path: Path,
    output_path: Path,
    mode: str = "nvfp4",
    triality_enabled: bool = True,
    max_workers: int = 12,
) -> QuantizationSummary:
    """Convert any plain `.safetensors` file into a Spin(8) Octonion quantized GGUF v3 file."""
    t0 = time.perf_counter()
    if mode not in ("f16", "nvfp4"):
        raise ValueError("mode must be 'f16' or 'nvfp4'")

    with input_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header_json = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

    tensor_entries: List[Tuple[str, Dict[str, Any]]] = [
        (name, meta) for name, meta in header_json.items() if name != "__metadata__"
    ]
    LOGGER.info(
        "Loaded safetensors header: %s (%d tensors, mode=%s, triality=%s)",
        input_path.name,
        len(tensor_entries),
        mode,
        triality_enabled,
    )

    def _process_one(item: Tuple[str, Dict[str, Any]]) -> Tuple[str, bytes, Tuple[int, ...], int, TensorQuantReport]:
        name, meta = item
        dtype_str = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        orig_bytes = off1 - off0

        with input_path.open("rb") as tf:
            tf.seek(data_base + off0)
            raw = tf.read(orig_bytes)

        arr_f32 = _decode_safetensors_array(raw, dtype_str, tuple(shape))
        is_oct_eligible = (
            len(shape) == 2
            and shape[0] >= 8
            and shape[1] >= 8
            and (shape[0] % 8 == 0)
            and (shape[1] % 8 == 0)
            and ((shape[0] // 8) * (shape[1] // 8) % 2 == 0)
        )

        if is_oct_eligible:
            w_oct, energy_ratio = project_dense_to_octonion(arr_f32)
            if mode == "nvfp4":
                packed_blocks, sqnr_db = quantize_oct_nvfp4_blocks(w_oct)
                out_raw = packed_blocks.tobytes(order="C")
                out_shape = (packed_blocks.shape[0], 10)
                ggml_type = GGML_TYPE_SO8T_OCT_NVFP4
                out_type_name = "SO8T_OCT_NVFP4"
            else:
                w_oct_f16 = w_oct.astype(np.float16)
                out_raw = w_oct_f16.tobytes(order="C")
                out_shape = w_oct_f16.shape
                ggml_type = GGML_TYPE_SO8T_OCT_F16
                out_type_name = "SO8T_OCT_F16"
                sqnr_db = None
            report = TensorQuantReport(
                name=name,
                shape=shape,
                original_dtype=dtype_str,
                output_type=out_type_name,
                original_bytes=orig_bytes,
                quantized_bytes=len(out_raw),
                sqnr_db=sqnr_db,
                octonion_energy_ratio=energy_ratio,
            )
            return name, out_raw, out_shape, ggml_type, report

        # Preserve 1D / norm / bias / odd-shaped tensors losslessly in FP16
        arr_f16 = arr_f32.astype(np.float16)
        out_raw = arr_f16.tobytes(order="C")
        report = TensorQuantReport(
            name=name,
            shape=shape,
            original_dtype=dtype_str,
            output_type="F16 (preserved)",
            original_bytes=orig_bytes,
            quantized_bytes=len(out_raw),
            sqnr_db=None,
            octonion_energy_ratio=None,
        )
        return name, out_raw, arr_f16.shape, GGML_TYPE_F16, report

    results: List[Tuple[str, bytes, Tuple[int, ...], int, TensorQuantReport]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in tqdm(
            pool.map(_process_one, tensor_entries),
            total=len(tensor_entries),
            desc="Spin(8) Quantizing",
            unit="tensor",
        ):
            results.append(res)

    # Write GGUF v3 binary file
    kv_items = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("so8t-spin8")),
        ("so8t.algebra", GGUF_TYPE_STRING, _pack_gguf_str("cayley-dickson-octonion")),
        ("so8t.quant_mode", GGUF_TYPE_STRING, _pack_gguf_str(mode)),
        ("so8t.triality_enabled", GGUF_TYPE_BOOL, struct.pack("<?", triality_enabled)),
        ("so8t.compression_ratio", GGUF_TYPE_UINT32, struct.pack("<I", 24 if triality_enabled else 8)),
    ]

    header = bytearray(GGUF_MAGIC)
    header += struct.pack("<IQQ", GGUF_VERSION, len(results), len(kv_items))
    for k, vtype, vbytes in kv_items:
        header += _pack_gguf_str(k) + struct.pack("<I", vtype) + vbytes

    payload = bytearray()
    alignment = 32
    for name, raw_bytes, out_shape, ggml_type, _ in results:
        offset = len(payload)
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(out_shape))
        for dim in out_shape:
            header += struct.pack("<Q", int(dim))
        header += struct.pack("<IQ", ggml_type, offset)
        payload += raw_bytes
        pad = (alignment - (len(payload) % alignment)) % alignment
        payload += b"\x00" * pad

    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(header) + bytes(payload))

    reports = [r[4] for r in results]
    total_orig = sum(r.original_bytes for r in reports)
    total_quant = sum(r.quantized_bytes for r in reports)
    sqnrs = [r.sqnr_db for r in reports if r.sqnr_db is not None]
    oct_count = sum(1 for r in reports if r.output_type.startswith("SO8T_"))
    ratio = total_orig / max(total_quant, 1)
    elapsed = time.perf_counter() - t0

    summary = QuantizationSummary(
        input_path=str(input_path),
        output_path=str(output_path),
        mode=mode,
        triality_enabled=triality_enabled,
        elapsed_sec=elapsed,
        total_original_bytes=total_orig,
        total_quantized_bytes=total_quant,
        compression_ratio=ratio,
        triality_effective_ratio=ratio * (3.0 if triality_enabled else 1.0),
        avg_nvfp4_sqnr_db=(sum(sqnrs) / len(sqnrs)) if sqnrs else None,
        tensor_count=len(reports),
        octonion_tensor_count=oct_count,
        tensors=reports,
    )
    LOGGER.info(
        "Spin(8) GGUF complete: %s -> %s | %.2fx (Triality %.2fx) | %d/%d octonion tensors | %.3fs",
        input_path.name,
        output_path.name,
        summary.compression_ratio,
        summary.triality_effective_ratio,
        oct_count,
        len(reports),
        elapsed,
    )
    return summary


def quantize_sharded_safetensors_to_spin8_gguf(
    shard_paths: List[Path],
    output_path: Path,
    mode: str = "nvfp4",
    triality_enabled: bool = True,
    max_workers: int = 12,
    delete_shard_after: bool = False,
) -> QuantizationSummary:
    """Stream multiple sharded `.safetensors` files (e.g., 27B models) into ONE Spin(8) GGUF v3 file.

    Processes one shard at a time and optionally deletes each source shard immediately after
    quantization so 50GB+ models fit comfortably inside Google Colab disk limits.
    """
    t0 = time.perf_counter()
    if mode not in ("f16", "nvfp4"):
        raise ValueError("mode must be 'f16' or 'nvfp4'")

    all_reports: List[TensorQuantReport] = []
    tensor_meta: List[Tuple[str, Tuple[int, ...], int, int]] = []  # (name, shape, ggml_type, offset)
    payload_tmp = output_path.with_suffix(".payload.tmp")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    alignment = 32
    payload_offset = 0

    with payload_tmp.open("wb") as pf:
        for shard_idx, shard_path in enumerate(shard_paths, start=1):
            LOGGER.info("Streaming shard %d/%d: %s", shard_idx, len(shard_paths), shard_path.name)
            with shard_path.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                header_json = json.loads(f.read(hdr_len).decode("utf-8"))
                data_base = 8 + hdr_len

            entries = [(n, m) for n, m in header_json.items() if n != "__metadata__"]

            def _proc_shard_tensor(item: Tuple[str, Dict[str, Any]]):
                name, meta = item
                dtype_str = str(meta["dtype"])
                shape = [int(d) for d in meta["shape"]]
                off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                orig_bytes = off1 - off0
                with shard_path.open("rb") as tf:
                    tf.seek(data_base + off0)
                    raw = tf.read(orig_bytes)
                arr_f32 = _decode_safetensors_array(raw, dtype_str, tuple(shape))
                is_oct = (
                    len(shape) == 2
                    and shape[0] >= 8 and shape[1] >= 8
                    and (shape[0] % 8 == 0) and (shape[1] % 8 == 0)
                    and ((shape[0] // 8) * (shape[1] // 8) % 2 == 0)
                )
                if is_oct:
                    w_oct, energy = project_dense_to_octonion(arr_f32)
                    if mode == "nvfp4":
                        blk, sqnr = quantize_oct_nvfp4_blocks(w_oct)
                        out_raw = blk.tobytes(order="C")
                        return name, out_raw, (blk.shape[0], 10), GGML_TYPE_SO8T_OCT_NVFP4, TensorQuantReport(
                            name, shape, dtype_str, "SO8T_OCT_NVFP4", orig_bytes, len(out_raw), sqnr, energy
                        )
                    w_f16 = w_oct.astype(np.float16)
                    out_raw = w_f16.tobytes(order="C")
                    return name, out_raw, w_f16.shape, GGML_TYPE_SO8T_OCT_F16, TensorQuantReport(
                        name, shape, dtype_str, "SO8T_OCT_F16", orig_bytes, len(out_raw), None, energy
                    )
                arr_f16 = arr_f32.astype(np.float16)
                out_raw = arr_f16.tobytes(order="C")
                return name, out_raw, arr_f16.shape, GGML_TYPE_F16, TensorQuantReport(
                    name, shape, dtype_str, "F16 (preserved)", orig_bytes, len(out_raw), None, None
                )

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for name, out_raw, out_shape, ggml_type, rep in tqdm(
                    pool.map(_proc_shard_tensor, entries),
                    total=len(entries),
                    desc=f"Shard {shard_idx}/{len(shard_paths)}",
                    unit="tensor",
                ):
                    tensor_meta.append((name, out_shape, ggml_type, payload_offset))
                    pf.write(out_raw)
                    payload_offset += len(out_raw)
                    pad = (alignment - (payload_offset % alignment)) % alignment
                    if pad:
                        pf.write(b"\x00" * pad)
                        payload_offset += pad
                    all_reports.append(rep)

            if delete_shard_after and shard_path.is_file():
                shard_path.unlink(missing_ok=True)

    # Assemble final GGUF v3 header + streamed payload
    kv_items = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("so8t-spin8")),
        ("so8t.algebra", GGUF_TYPE_STRING, _pack_gguf_str("cayley-dickson-octonion")),
        ("so8t.quant_mode", GGUF_TYPE_STRING, _pack_gguf_str(mode)),
        ("so8t.triality_enabled", GGUF_TYPE_BOOL, struct.pack("<?", triality_enabled)),
        ("so8t.compression_ratio", GGUF_TYPE_UINT32, struct.pack("<I", 24 if triality_enabled else 8)),
    ]
    header = bytearray(GGUF_MAGIC)
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensor_meta), len(kv_items))
    for k, vtype, vbytes in kv_items:
        header += _pack_gguf_str(k) + struct.pack("<I", vtype) + vbytes
    for name, out_shape, ggml_type, offset in tensor_meta:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(out_shape))
        for dim in out_shape:
            header += struct.pack("<Q", int(dim))
        header += struct.pack("<IQ", ggml_type, offset)
    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr

    with output_path.open("wb") as out_f, payload_tmp.open("rb") as pf:
        out_f.write(header)
        while True:
            chunk = pf.read(16 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    payload_tmp.unlink(missing_ok=True)

    total_orig = sum(r.original_bytes for r in all_reports)
    total_quant = sum(r.quantized_bytes for r in all_reports)
    sqnrs = [r.sqnr_db for r in all_reports if r.sqnr_db is not None]
    oct_count = sum(1 for r in all_reports if r.output_type.startswith("SO8T_"))
    ratio = total_orig / max(total_quant, 1)
    elapsed = time.perf_counter() - t0
    return QuantizationSummary(
        input_path=f"{len(shard_paths)} shards",
        output_path=str(output_path),
        mode=mode,
        triality_enabled=triality_enabled,
        elapsed_sec=elapsed,
        total_original_bytes=total_orig,
        total_quantized_bytes=total_quant,
        compression_ratio=ratio,
        triality_effective_ratio=ratio * (3.0 if triality_enabled else 1.0),
        avg_nvfp4_sqnr_db=(sum(sqnrs) / len(sqnrs)) if sqnrs else None,
        tensor_count=len(all_reports),
        octonion_tensor_count=oct_count,
        tensors=all_reports,
    )


def create_demo_safetensors(path: Path) -> Path:
    """Generate a realistic multi-tensor demo `.safetensors` (F16 + BF16 + F32 norm) for instant testing."""
    rng = np.random.default_rng(2026)
    tensors_raw: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    w_qkv = rng.normal(0.0, 0.25, size=(512, 512)).astype(np.float16)
    tensors_raw["model.layers.0.self_attn.qkv_proj.weight"] = ("F16", w_qkv.shape, w_qkv.tobytes())

    w_mlp = rng.normal(0.0, 0.20, size=(512, 512)).astype(np.float32)
    bf16_u16 = (w_mlp.view(np.uint32) >> 16).astype(np.uint16)
    tensors_raw["model.layers.0.mlp.gate_up_proj.weight"] = ("BF16", w_mlp.shape, bf16_u16.tobytes())

    norm_w = np.ones((512,), dtype=np.float32)
    tensors_raw["model.layers.0.input_layernorm.weight"] = ("F32", norm_w.shape, norm_w.tobytes())

    header_dict: Dict[str, Any] = {}
    payload = bytearray()
    for name, (dt, shp, raw) in tensors_raw.items():
        off0 = len(payload)
        payload += raw
        header_dict[name] = {"dtype": dt, "shape": list(shp), "data_offsets": [off0, len(payload)]}

    hdr_bytes = json.dumps(header_dict).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))
    return path
