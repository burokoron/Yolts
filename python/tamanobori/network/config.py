from __future__ import annotations

from dataclasses import dataclass

from tamanobori.versions import FEATURES1_NUM, FEATURES2_NUM


def _validate_block_schedule(schedule: tuple[str, ...]) -> None:
    if not schedule:
        msg = "block_schedule must not be empty"
        raise ValueError(msg)

    for block_type in schedule:
        if block_type == "I":
            msg = "InceptionBlock is not implemented"
            raise NotImplementedError(msg)
        if block_type == "T":
            msg = "TransformerBlock is not implemented"
            raise NotImplementedError(msg)
        if block_type != "O":
            msg = f"unsupported block type: {block_type!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class NetworkConfig:
    features1_num: int
    features2_num: int
    channels: int = 128
    adapter_channels: int = 128
    block_schedule: tuple[str, ...] = ("O", "O", "O", "O")
    layers_per_osa_block: int = 4
    state_head_channels: int = 27
    state_head_hidden_dim: int = 256

    def __post_init__(self) -> None:
        _validate_block_schedule(self.block_schedule)
        if self.state_head_channels <= 0:
            msg = "state_head_channels must be positive"
            raise ValueError(msg)
        if self.state_head_hidden_dim <= 0:
            msg = "state_head_hidden_dim must be positive"
            raise ValueError(msg)

    @classmethod
    def default(cls) -> NetworkConfig:
        return cls(
            features1_num=FEATURES1_NUM,
            features2_num=FEATURES2_NUM,
        )
