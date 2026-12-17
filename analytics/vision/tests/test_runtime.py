import pytest
from control_room_vision.runtime import (
    RuntimeUnavailableError,
    TorchCapabilities,
    select_torch_device,
)


def test_auto_device_prefers_apple_mps() -> None:
    capabilities = TorchCapabilities(mps=True, cuda=False)

    assert select_torch_device("auto", capabilities=capabilities) == "mps"


def test_auto_device_falls_back_to_cpu() -> None:
    capabilities = TorchCapabilities(mps=False, cuda=False)

    assert select_torch_device("auto", capabilities=capabilities) == "cpu"


def test_explicit_unavailable_device_is_rejected() -> None:
    capabilities = TorchCapabilities(mps=False, cuda=False)

    with pytest.raises(RuntimeUnavailableError, match="mps"):
        select_torch_device("mps", capabilities=capabilities)


def test_cpu_is_always_available() -> None:
    capabilities = TorchCapabilities(mps=False, cuda=False)

    assert select_torch_device("cpu", capabilities=capabilities) == "cpu"
