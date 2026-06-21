from __future__ import annotations

from dataclasses import dataclass

from tamanobori.versions import FEATURES1_NUM, FEATURES2_NUM


@dataclass(frozen=True)
class NetworkConfig:
    features1_num: int
    features2_num: int
    channels: int = 128
    layers_per_osa_block: int = 4

    @classmethod
    def default(cls) -> NetworkConfig:
        return cls(
            features1_num=FEATURES1_NUM,
            features2_num=FEATURES2_NUM,
        )
