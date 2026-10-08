"""Generate 1D viscous Burgers' equation trajectories.

    u_t + u * u_x = nu * u_xx,   x in [0, 1) periodic

Method: pseudo-spectral in space (2/3-rule dealiasing) with an integrating-factor
RK4 time stepper, so the stiff diffusion term is handled exactly.

Usage:
    python generate_data.py                       # 1000 trajectories, defaults
    python generate_data.py --n_traj 50 --plot    # quick test + example figure

Output: data/burgers_nu0.01.npz containing
    u : float32 array, shape (n_traj, n_frames, n_x)
    x : grid points, shape (n_x,)
    t : saved times, shape (n_frames,)
    nu: viscosity
"""
import argparse
import os

import numpy as np


def random_initial_conditions(n_traj, n_x, rng, n_modes=8):
    """Smooth random periodic initial conditions built from a few Fourier modes."""
    x = np.arange(n_x) / n_x
    u0 = np.zeros((n_traj, n_x))
    for k in range(1, n_modes + 1):
        a = rng.normal(size=(n_traj, 1)) / k  # amplitude decays with frequency
        b = rng.normal(size=(n_traj, 1)) / k
        u0 += a * np.sin(2 * np.pi * k * x) + b * np.cos(2 * np.pi * k * x)
    # rescale each trajectory so max |u0| is between 0.5 and 1.0
    target = rng.uniform(0.5, 1.0, size=(n_traj, 1))
    u0 *= target / np.abs(u0).max(axis=1, keepdims=True)
    return u0


def solve_burgers(u0, nu, t_final, n_frames, n_sub):
    """Integrate Burgers' equation; return array of shape (n_traj, n_frames, n_x)."""
    n_traj, n_x = u0.shape
    dt_save = t_final / (n_frames - 1)
    dt = dt_save / n_sub

    k = 2 * np.pi * np.fft.rfftfreq(n_x, d=1.0 / n_x)  # wavenumbers for L = 1
    dealias = (np.arange(len(k)) <= n_x // 3).astype(float)

    E = np.exp(-nu * k**2 * dt / 2)  # half-step diffusion factor
    E2 = E**2

    def nonlinear(v):
        # -(u*u_x) = -0.5 * d/dx (u^2)
        u = np.fft.irfft(v, n=n_x, axis=-1)
        return -0.5j * k * np.fft.rfft(u * u, axis=-1) * dealias

    v = np.fft.rfft(u0, axis=-1)
    out = np.empty((n_traj, n_frames, n_x), dtype=np.float32)
    out[:, 0] = u0
    for frame in range(1, n_frames):
        for _ in range(n_sub):
            a = dt * nonlinear(v)
            b = dt * nonlinear(E * (v + a / 2))
            c = dt * nonlinear(E * v + b / 2)
            d = dt * nonlinear(E2 * v + E * c)
            v = E2 * v + (E2 * a + 2 * E * (b + c) + d) / 6
        out[:, frame] = np.fft.irfft(v, n=n_x, axis=-1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_traj", type=int, default=1000)
    p.add_argument("--n_x", type=int, default=256, help="grid points")
    p.add_argument("--nu", type=float, default=0.01, help="viscosity")
    p.add_argument("--t_final", type=float, default=2.0)
    p.add_argument("--n_frames", type=int, default=101, help="saved time frames")
    p.add_argument("--n_sub", type=int, default=10, help="solver substeps per saved frame")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="data/burgers_nu0.01.npz")
    p.add_argument("--plot", action="store_true", help="save an example space-time plot")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    u0 = random_initial_conditions(args.n_traj, args.n_x, rng)
    u = solve_burgers(u0, args.nu, args.t_final, args.n_frames, args.n_sub)

    if not np.isfinite(u).all():
        raise RuntimeError("Solver produced NaN/inf. Try a larger --n_sub or smaller amplitude.")

    x = np.arange(args.n_x) / args.n_x
    t = np.linspace(0, args.t_final, args.n_frames)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, u=u, x=x, t=t, nu=args.nu)
    print(f"Saved {args.out}: u shape {u.shape}, max |u| = {np.abs(u).max():.3f}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs("results", exist_ok=True)
        plt.figure(figsize=(6, 4))
        plt.imshow(u[0].T, origin="lower", aspect="auto", extent=[0, args.t_final, 0, 1], cmap="RdBu_r")
        plt.colorbar(label="u")
        plt.xlabel("t")
        plt.ylabel("x")
        plt.title("Example Burgers' trajectory")
        plt.tight_layout()
        plt.savefig("results/example_trajectory.png", dpi=150)
        print("Saved results/example_trajectory.png")


if __name__ == "__main__":
    main()