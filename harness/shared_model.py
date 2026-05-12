import torch
import torch.nn as nn

class SharedExpert(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=128, output_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class SpecializedHead(nn.Module):
    def __init__(self, in_features=128, out_features=32):
        super().__init__()
        self.head = nn.Linear(in_features, out_features)
    def forward(self, x):
        return self.head(x)

class SharedExpertMoE(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=128, output_dim=32):
        super().__init__()
        self.shared = SharedExpert(input_dim, hidden_dim, output_dim)
        self.heads = nn.ModuleList()
        self.emb_dim = hidden_dim
        self.out_dim = output_dim

    def add_head(self):
        """Agrega una nueva cabeza especializada (para un nuevo silo)."""
        new_head = SpecializedHead(self.emb_dim, self.out_dim)
        self.heads.append(new_head)
        return len(self.heads) - 1

    def forward(self, x, head_id):
        feat = self.shared(x)
        return self.heads[head_id](feat)

    def freeze_shared(self):
        for p in self.shared.parameters():
            p.requires_grad = False

    def unfreeze_shared(self):
        for p in self.shared.parameters():
            p.requires_grad = True