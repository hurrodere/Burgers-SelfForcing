"""Look at the generated Burgers' data.

Saves two figures:
  results/trajectory_grid.png   - 9 randomly chosen trajectories on a shared color scale
  results/energy_over_time.png  - average energy (mean of u^2) vs time across all trajectories

Usage:
    python3 view_trajectories.py
    python3 view_trajectories.py --seed 1          # a different random set of 9
    python3 view_trajectories.py --data data/burgers_nu0.01.npz
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/burgers_nu0.01.npz")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out_dir", default="results")
args = p.parse_args()

d = np.load(args.data)
u, t = d["u"], d["t"]
os.makedirs(args.out_dir, exist_ok=True)

# --- 3x3 grid of random trajectories ---
rng = np.random.default_rng(args.seed)
idx = rng.choice(len(u), size=9, replace=False)
vmax = np.abs(u[idx]).max()

fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True)
for ax, i in zip(axes.ravel(), idx):
    im = ax.imshow(u[i].T, origin="lower", aspect="auto", extent=[t[0], t[-1], 0, 1],
                   cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title(f"trajectory {i}", fontsize=9)
for ax in axes[-1]:
    ax.set_xlabel("t")
for ax in axes[:, 0]:
    ax.set_ylabel("x")
fig.colorbar(im, ax=axes, label="u", shrink=0.8)
fig.savefig(os.path.join(args.out_dir, "trajectory_grid.png"), dpi=150, bbox_inches="tight")
print("Saved", os.path.join(args.out_dir, "trajectory_grid.png"), "- trajectories:", sorted(idx.tolist()))

# --- energy over time for the whole dataset ---
energy = (u**2).mean(axis=2)  # shape (n_traj, n_frames)
mean = energy.mean(axis=0)
lo, hi = np.percentile(energy, [10, 90], axis=0)

plt.figure(figsize=(6, 4))
plt.fill_between(t, lo, hi, alpha=0.3, label="10th-90th percentile")
plt.plot(t, mean, label="mean")
plt.xlabel("t")
plt.ylabel("energy (mean of u^2)")
plt.title("Energy over time (should only decrease)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, "energy_over_time.png"), dpi=150)
print("Saved", os.path.join(args.out_dir, "energy_over_time.png"))
print(f"Mean energy: t={t[0]:.2f} -> {mean[0]:.4f}, t={t[-1]:.2f} -> {mean[-1]:.4f}")