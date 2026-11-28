import os

import torch

from config_loader import load_config
from data import CONTEXT_LENGTH, HORIZON, build_data, typical_step_change
from evaluation import chained_error, one_step_error
from gated_predictor import GatedPredictor
from plain_predictor import count_parameter
from readout_predictor import ReadoutPredictor
from seed_helper import set_seed
from training import teacher_forcing_loss, train

# Step 1: settings and data
config = load_config()
data = build_data()
normaliser = data["normaliser"]
test_states, test_pushes = data["windows"]["test"]
typical_change = typical_step_change(data)
settings = config["teacher_forcing_training"]
gated_settings = config["gated_predictor"]
os.makedirs("outputs", exist_ok=True)

# Step 2: build version E
set_seed(config["model_seed"])
model_e = GatedPredictor(model_width=gated_settings["model_width"],
                         gate_width=gated_settings["gate_width"],
                         number_of_layers=gated_settings["number_of_layers"],
                         change_scale=typical_change)
print("parameters E:", count_parameter(model_e))

# Step 3: train it exactly like Stage 4 (teacher forcing, same settings)
set_seed(config["model_seed"])
train(model=model_e,
      batch_size=int(settings["batch_size"]),
      data=data,
      epochs=settings["epochs"],
      learning_rate=settings["learning_rate"],
      loss_function=teacher_forcing_loss)
torch.save(model_e.state_dict(), "outputs/stage5_E_gated.pt")

# Step 4: load Stage 4's version D for a side-by-side comparison
model_d = ReadoutPredictor(config["plain_predictor"]["hidden_size"],
                           predict_change=True, use_scaling=True,
                           change_scale=typical_change, use_anchor=True)
model_d.load_state_dict(torch.load("outputs/stage4_D_change_scaling_anchor.pt"))

# Step 5: measure both on the test windows
results = []
for name, model in [("D plain body", model_d), ("E gated body", model_e)]:
    one_step = one_step_error(model=model, state_window=test_states,
                              push_window=test_pushes, normaliser=normaliser)
    chained = chained_error(model=model, state_window=test_states, push_window=test_pushes,
                            context_length=CONTEXT_LENGTH, horizon=HORIZON,
                            normaliser=normaliser)
    results.append((name, count_parameter(model), one_step, chained))

# Step 6: the table
baseline = results[0][3]["overall"]
print("\nRESULT - Stage 5, teacher forcing, seed 0, real units (smaller is better)")
print(f"{'version':14s} {'parameters':>10s} {'one-step':>9s} {'step 50':>8s} {'50-step':>8s} {'vs D':>7s} {'blown up':>9s}")
for name, parameters, one_step, chained in results:
    change_percent = (chained["overall"] - baseline) / baseline * 100
    print(f"{name:14s} {parameters:10d} {one_step:9.4f} {chained['per_step'][HORIZON - 1]:8.4f} "
          f"{chained['overall']:8.4f} {change_percent:+6.0f}% {chained['blown_up']:9d}")