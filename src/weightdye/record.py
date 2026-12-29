"""Record loaded tensors."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Recorded:
    """A CPU copy of a loaded tensor and its original memory layout."""

    values: torch.Tensor
    is_parameter: bool
    storage: tuple[str, int]
    offset: int  # in bytes
    strides: tuple[int, ...]  # in bytes

    def addresses(self) -> torch.Tensor:
        result = torch.tensor(self.offset)
        for size, stride in zip(self.values.shape, self.strides, strict=True):
            result = result[..., None] + torch.arange(size) * stride
        return result.reshape(-1)


def snapshot(model: nn.Module | Mapping[str, torch.Tensor]) -> dict[str, Recorded]:
    """Record all parameters and floating-point buffers."""
    parameters: dict[str, torch.Tensor] = {}
    buffers: dict[str, torch.Tensor] = {}
    if isinstance(model, nn.Module):
        parameters.update(model.named_parameters(remove_duplicate=False))
        buffers.update(model.named_buffers(remove_duplicate=False))
    else:
        parameters.update(model)
    return {
        name: _copy(tensor, name in parameters)
        for name, tensor in (parameters | buffers).items()
        if tensor.is_floating_point()
    }


def _copy(tensor: torch.Tensor, is_parameter: bool) -> Recorded:
    size = tensor.element_size()
    return Recorded(
        values=tensor.detach().to("cpu", copy=True),
        is_parameter=is_parameter,
        storage=(str(tensor.device), tensor.untyped_storage().data_ptr()),
        offset=int(tensor.storage_offset()) * size,
        strides=tuple(stride * size for stride in tensor.stride()),
    )
