import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphContrastiveLearning(nn.Module):

    def __init__(self, embed_dim, temperature=0.1, aug_ratio=0.2):
        super().__init__()
        if temperature <= 0 or not 0 <= aug_ratio <= 1:
            raise ValueError("Expected a positive temperature and a mask ratio in [0, 1]")
        self.temperature = temperature
        self.aug_ratio = aug_ratio
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _augment_single(self, z):
        # Among Bernoulli-selected dimensions, replace at most floor(d/2)
        # per drug. Random ranks avoid favoring any feature position.
        draws = torch.rand_like(z)
        ranks = draws.argsort(dim=-1).argsort(dim=-1)
        replace = (draws < self.aug_ratio) & (ranks < z.size(-1) // 2)
        return torch.where(replace, 0.1 * torch.randn_like(z), z)

    def augment(self, z):
        return self._augment_single(z), self._augment_single(z)

    def forward(self, z):
        return self.contrastive_loss(*self.augment(z))

    def contrastive_loss(self, z1, z2):
        p1 = F.normalize(self.projector(z1), dim=1)
        p2 = F.normalize(self.projector(z2), dim=1)
        logits = (p1 @ p2.t()) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return (F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.t(), labels)) / 2
