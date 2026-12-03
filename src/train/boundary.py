import torch
from torch import nn
from torch.nn import functional as functional

from ..collect.snapshot import DIMENSIONS


class BoundaryHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.projection = nn.Linear(hidden_size, len(DIMENSIONS))

    def forward(self, features, dimensions):
        logits = self.projection(features)
        return logits.gather(1, dimensions.unsqueeze(1)).squeeze(1)


def reward_loss(logits, internal_rewards, external_rewards, entropy_weight=0.0):
    probabilities = torch.sigmoid(logits)
    entropy = -probabilities * functional.logsigmoid(logits)
    entropy -= (1 - probabilities) * functional.logsigmoid(-logits)
    utility = probabilities * internal_rewards + (1 - probabilities) * external_rewards
    return -(utility + entropy_weight * entropy).mean()
