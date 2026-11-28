import torch
import torch.nn as nn

from gated_layer import GatedLayer


class GatedPredictor(nn.Module):
    def __init__(self, model_width, gate_width, number_of_layers, change_scale):
        super().__init__()

        # Step 1: embedding: 3 inputs -> model_width features (with bias, no bend)
        self.embedding = nn.Linear(3, model_width)

        # Step 2: the gated layers, built one after another
        layer_list = []
        for layer_number in range(number_of_layers):
            one_layer = GatedLayer(model_width, gate_width)
            layer_list.append(one_layer)
        # ModuleList (not a plain Python list) so PyTorch finds and trains their weights
        self.layers = nn.ModuleList(layer_list)

        # Step 3: head: model_width features -> 2 numbers (the network's part of the change)
        self.head = nn.Linear(model_width, 2)

        # Step 4: the anchor from Stage 4 (straight-line path, starts at zero)
        self.anchor = nn.Linear(3, 2, bias=False)
        nn.init.zeros_(self.anchor.weight)

        # Step 5: the output scale from Stage 4 (fixed, saved, never trained)
        scale = torch.tensor(change_scale, dtype=torch.float32)
        self.register_buffer("change_scale", scale)

    def forward(self, current_states, pushes):
        # Step 1: state and push side by side -> [..., 3]
        inputs = torch.cat([current_states, pushes], dim=-1)

        # Step 2: the body: embedding, then every gated layer in turn
        features = self.embedding(inputs)
        for layer in self.layers:
            features = layer(features)

        # Step 3: the network's part of the change
        network_output = self.head(features)

        # Step 4: the anchor's part of the change
        anchor_output = self.anchor(inputs)

        # Step 5: add, scale, and add to the current state (Stage 4's readout)
        change = (network_output + anchor_output) * self.change_scale
        next_states = current_states + change
        return next_states