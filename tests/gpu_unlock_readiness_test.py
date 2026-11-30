"""CPU-only tests for gpu-unlock eligibility parsing (no GPU required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = REPO_ROOT / "scripts" / "gpu_unlock_readiness.py"
_SPEC = importlib.util.spec_from_file_location("gpu_unlock_readiness", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
readiness = importlib.util.module_from_spec(_SPEC)
sys.modules["gpu_unlock_readiness"] = readiness
_SPEC.loader.exec_module(readiness)


def test_parse_pci_device_id() -> None:
    assert readiness.parse_pci_device_id("0x221610DE") == 0x2216
    assert readiness.parse_pci_device_id("0x2D0410DE") == 0x2D04
    assert readiness.parse_pci_device_id("not-an-id") is None


def test_parse_supported_devices_from_recipes_snippet() -> None:
    snippet = """
    #define GA102(id) { id, 0x172, &ga10x }
    static const struct gu_card cards[] = {
        GA102(0x2204), GA102(0x2216),
        AD104(0x2782),
    };
    """
    supported = readiness.parse_supported_devices(snippet)
    assert supported[0x2216] == "GA102"
    assert supported[0x2782] == "AD104"
    assert 0x2D04 not in supported


def test_parse_supported_devices_reads_real_submodule() -> None:
    recipes = REPO_ROOT / "third_party" / "gpu-unlock" / "kernel" / "gpu_unlock" / "recipes.c"
    supported = readiness.parse_supported_devices(recipes.read_text(encoding="utf-8"))
    assert supported[0x2216] == "GA102"  # RTX 3080
    assert 0x2D04 not in supported  # RTX 5060 Ti / Blackwell


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
