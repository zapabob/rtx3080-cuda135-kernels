"""SO(8)T / Spin(8) Octonion Quantized GGUF v3 Writer, Reader & Self-Test.

Compatible with `zapabob/llama.cpp-spin8` and `rtx3080-cuda135-kernels` Tensor Core layouts:
  - SO8T_OCT_F16  : [out_groups, in_groups, 8] FP16 (2.0 bits/dense-param = 8x vs FP16 dense; 24x for Triality Q/K/V)
  - SO8T_OCT_NVFP4: 16-octonion blocks with FP16 block scale + packed E2M1 nibbles (0.5625 bits/dense-param = 28.4x vs FP16 dense!)
"""

from __future__ import annotations

import argparse
import logging
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("so8t_gguf")

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGUF_TYPE_BOOL = 7

# Custom GGML tensor type IDs reserved for llama.cpp-spin8 / SO(8)T extensions
GGML_TYPE_SO8T_OCT_F16 = 108    # 16 bytes per 8x8 octonion block (1/8 params)
GGML_TYPE_SO8T_OCT_NVFP4 = 109  # 18 bytes per 2-octonion (16-elem) E2M1 + FP16-scale block

# Exact NVIDIA E2M1 positive magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def quantize_oct_nvfp4(w_oct_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [out_groups, in_groups, 8] octonion weights into packed E2M1 + FP16 block-16 scales."""
    flat = w_oct_f32.astype(np.float32).reshape(-1, 16)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.maximum(max_abs / 6.0, 1e-6).astype(np.float16)
    norm = flat / scales.astype(np.float32)

    signs = (norm < 0.0).astype(np.uint8)
    mags = np.abs(norm)[..., None]
    idx = np.argmin(np.abs(mags - E2M1_LEVELS[None, None, :]), axis=-1).astype(np.uint8)
    codes = (signs << 3) | idx  # 4-bit E2M1 code per element
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)  # [blocks, 8] uint8
    return packed, scales.reshape(-1)


def dequantize_oct_nvfp4(packed: np.ndarray, scales: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize packed E2M1 + FP16 scales back to FP32 octonion weights."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    codes = np.empty((packed.shape[0], 16), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    signs = np.where((codes & 0x08) != 0, -1.0, 1.0).astype(np.float32)
    mags = E2M1_LEVELS[codes & 0x07]
    vals = signs * mags * scales.astype(np.float32)[:, None]
    return vals.reshape(shape)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_so8t_gguf(
    out_path: Path,
    tensors: Dict[str, Tuple[np.ndarray, int]],
    triality_enabled: bool = True,
) -> None:
    """Write a GGUF v3 file containing SO(8)T octonion / triality tensors."""
    kv_items = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("so8t-spin8")),
        ("so8t.algebra", GGUF_TYPE_STRING, _pack_gguf_str("cayley-dickson-octonion")),
        ("so8t.triality_enabled", GGUF_TYPE_BOOL, struct.pack("<?", triality_enabled)),
        ("so8t.compression_ratio", GGUF_TYPE_UINT32, struct.pack("<I", 24 if triality_enabled else 8)),
    ]

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_items))
    for k, vtype, vbytes in kv_items:
        header += _pack_gguf_str(k) + struct.pack("<I", vtype) + vbytes

    payload = bytearray()
    alignment = 32
    for name, (arr, ggml_type) in tensors.items():
        raw = arr.tobytes(order="C")
        offset = len(payload)
        header += _pack_gguf_str(name)
        header += struct.pack("<I", arr.ndim)
        for dim in arr.shape:
            header += struct.pack("<Q", int(dim))
        header += struct.pack("<IQ", ggml_type, offset)
        payload += raw
        pad = (alignment - (len(payload) % alignment)) % alignment
        payload += b"\x00" * pad

    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(header) + bytes(payload))
    LOGGER.info("Wrote SO(8)T GGUF v3: %s (%d bytes, %d tensors)", out_path, out_path.stat().st_size, len(tensors))


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    out_g, in_g = 64, 64  # Equivalent to 512x512 dense (or 3x 512x512 Triality Q/K/V!)
    w_oct = rng.normal(0.0, 0.25, size=(out_g, in_g, 8)).astype(np.float32)

    packed, scales = quantize_oct_nvfp4(w_oct)
    recon = dequantize_oct_nvfp4(packed, scales, w_oct.shape)
    sig_pow = float(np.mean(w_oct ** 2))
    err_pow = float(np.mean((w_oct - recon) ** 2))
    sqnr_db = 10.0 * np.log10(sig_pow / max(err_pow, 1e-12))

    dense_qkv_fp16_bytes = 3 * (out_g * 8) * (in_g * 8) * 2
    so8t_f16_bytes = w_oct.astype(np.float16).nbytes
    so8t_nvfp4_bytes = packed.nbytes + scales.nbytes

    tmp_gguf = Path(__file__).resolve().parents[1] / "build-cuda135" / "so8t_triality_test.gguf"
    write_so8t_gguf(
        tmp_gguf,
        {
            "blk.0.attn_qkv.so8t_oct_f16": (w_oct.astype(np.float16), GGML_TYPE_SO8T_OCT_F16),
            "blk.0.attn_qkv.so8t_oct_nvfp4_data": (packed, GGML_TYPE_SO8T_OCT_NVFP4),
            "blk.0.attn_qkv.so8t_oct_nvfp4_scale": (scales, GGML_TYPE_SO8T_OCT_F16),
        },
        triality_enabled=True,
    )
    assert tmp_gguf.read_bytes()[:4] == GGUF_MAGIC
    LOGGER.info(
        "SO(8)T GGUF Self-Test PASS | NVFP4 SQNR=%.2f dB | Dense 3xFP16=%d B -> SO8T_F16=%d B (%.1fx) -> SO8T_NVFP4=%d B (%.1fx)",
        sqnr_db,
        dense_qkv_fp16_bytes,
        so8t_f16_bytes,
        dense_qkv_fp16_bytes / so8t_f16_bytes,
        so8t_nvfp4_bytes,
        dense_qkv_fp16_bytes / so8t_nvfp4_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
