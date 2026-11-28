import torch
import torch.nn as nn
import torch.nn.functional as F


class RootMeanSquareNorm(nn.Module):
    # main calls this RMSNorm (src/models/common.py)
    def __init__(self, width, small_number=1e-5):
        super().__init__()

        # Step 1: a tiny number that stops a division by zero
        self.small_number = small_number

        # Step 2: one trainable stretch per feature, starting at 1 (no change)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, features):
        # Step 1: the typical size of the feature vector (root of the mean square)
        squared = features * features
        mean_square = squared.mean(dim=-1, keepdim=True)
        typical_size = torch.sqrt(mean_square + self.small_number)

        # Step 2: divide by it, so the vector has typical size about 1
        normalised = features / typical_size

        # Step 3: let training stretch each feature again if it wants
        return normalised * self.weight


class GatedLayer(nn.Module):
    def __init__(self, model_width, gate_width):
        super().__init__()

        # Step 1: normalisation in front of the gate
        self.norm = RootMeanSquareNorm(model_width)

        # Step 2: ONE linear map makes both g and v (2 x gate_width numbers), no bias
        self.gate_in = nn.Linear(model_width, 2 * gate_width, bias=False)

        # Step 3: map the gated features back to model_width, no bias
        self.gate_out = nn.Linear(gate_width, model_width, bias=False)

    def forward(self, features):
        # Step 1: normalise a COPY for the gate (the original is kept for the residual)
        normalised = self.norm(features)

        # Step 2: make g and v, then split them in half along the last axis
        both = self.gate_in(normalised)            # [..., 2 x gate_width]
        g, v = both.chunk(2, dim=-1)               # each [..., gate_width]

        # Step 3: the gate: a real multiplication of two learned features
        gated = F.silu(g) * v                      # [..., gate_width]

        # Step 4: back to model_width
        gate_result = self.gate_out(gated)         # [..., model_width]

        # Step 5: residual connection: ADD to the original features
        return features + gate_result