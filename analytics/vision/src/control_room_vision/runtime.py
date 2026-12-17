"""Lazy hardware selection for optional PyTorch research inference."""

import importlib
from dataclasses import dataclass
from typing import Any, Literal

TorchDevice = Literal["mps", "cuda", "cpu"]


class RuntimeUnavailableError(RuntimeError):
    """Raised when a specifically requested accelerator is unavailable."""


class TorchDependencyError(RuntimeError):
    """Raised when PyTorch is required but is not installed."""


@dataclass(frozen=True, slots=True)
class TorchCapabilities:
    """Accelerators visible to the active PyTorch build."""

    mps: bool
    cuda: bool


def detect_torch_capabilities() -> TorchCapabilities:
    """Inspect PyTorch without importing it at package-import time."""

    try:
        torch: Any = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        raise TorchDependencyError(
            "Install the research runtime with: "
            "uv sync --project analytics/vision --extra research"
        ) from error
    return TorchCapabilities(
        mps=bool(torch.backends.mps.is_available()),
        cuda=bool(torch.cuda.is_available()),
    )


def select_torch_device(
    preference: Literal["auto", "mps", "cuda", "cpu"] = "auto",
    *,
    capabilities: TorchCapabilities | None = None,
) -> TorchDevice:
    """Choose a device deterministically and reject unavailable explicit requests."""

    available = capabilities or detect_torch_capabilities()
    if preference == "auto":
        if available.mps:
            return "mps"
        if available.cuda:
            return "cuda"
        return "cpu"
    if preference == "mps" and not available.mps:
        raise RuntimeUnavailableError("requested mps device is unavailable")
    if preference == "cuda" and not available.cuda:
        raise RuntimeUnavailableError("requested cuda device is unavailable")
    return preference
