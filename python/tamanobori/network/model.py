from __future__ import annotations

import torch
import torch.nn as nn

from tamanobori.network.config import NetworkConfig
from tamanobori.network.head_adapter import HeadAdapter
from tamanobori.network.move_label_head import MoveLabelHead
from tamanobori.network.osa_trunk import OSATrunk
from tamanobori.network.output import NetworkOutput
from tamanobori.network.state_head import StateHead
from tamanobori.network.stem import DualInputStem
from tamanobori.versions import OUTCOME_CAUSE_ORDER


class BakuretsuTamanoboriNetwork(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config

        self.stem = DualInputStem(config)
        self.trunk = OSATrunk(config)

        self.policy_adapter = HeadAdapter(config)
        self.q_adapter = HeadAdapter(config)
        self.state_adapter = HeadAdapter(config)

        self.policy_normal_head = MoveLabelHead(config)
        self.policy_style_head = MoveLabelHead(config)
        self.q_normal_result_head = MoveLabelHead(config)
        self.q_nyugyoku_head = MoveLabelHead(config)

        self.outcome_cause_head = StateHead(config, len(OUTCOME_CAUSE_ORDER))
        self.moves_left_head = StateHead(config, 1)

    def forward(
        self,
        features1: torch.Tensor,
        features2: torch.Tensor,
    ) -> NetworkOutput:
        shared = self.trunk(self.stem(features1, features2))

        policy_features = self.policy_adapter(shared)
        q_features = self.q_adapter(shared)
        state_features = self.state_adapter(shared)

        return NetworkOutput(
            policy_normal_logits=self.policy_normal_head(policy_features),
            policy_style_logits=self.policy_style_head(policy_features),
            q_normal_result_raw=self.q_normal_result_head(q_features),
            q_nyugyoku_raw=self.q_nyugyoku_head(q_features),
            outcome_cause_logits=self.outcome_cause_head(state_features),
            moves_left_pred=self.moves_left_head(state_features),
        )
