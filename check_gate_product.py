import torch
import torch.nn.functional as F

# a few (position, velocity) pairs, including negatives
positions = torch.tensor([2.0, -2.0, 1.5, 0.3])
velocities = torch.tensor([1.0, 1.0, -0.5, 2.0])

# Step 1: ONE gate: SiLU(position) x velocity
one_gate = F.silu(positions) * velocities

# Step 2: TWO gates: SiLU(position) x velocity - SiLU(-position) x velocity
gate_a = F.silu(positions) * velocities
gate_b = F.silu(-positions) * velocities
layer_1_feature = gate_a - gate_b                  # should equal position x velocity

# Step 3: a second layer does the same trick on position and that feature
gate_c = F.silu(positions) * layer_1_feature
gate_d = F.silu(-positions) * layer_1_feature
layer_2_feature = gate_c - gate_d                  # should equal position^2 x velocity

print("position:                    ", positions)
print("velocity:                    ", velocities)
print("one gate (rough):            ", one_gate)
print("two gates:                   ", layer_1_feature)
print("exact position x velocity:   ", positions * velocities)
print("two layers:                  ", layer_2_feature)
print("exact position^2 x velocity: ", positions * positions * velocities)
