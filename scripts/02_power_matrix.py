"""Step 2: power matrix over (Hs, Tp) with a damping-optimised linear PTO."""
import numpy as np
import matplotlib.pyplot as plt
from wecbem.hydro import HeaveHydro
from wecbem.seastate import best_damping, wave_power_per_metre

d = np.load("data/hydro_R5_T5.npz")
h = HeaveHydro(d["omega"], d["A"], d["B"], d["F"], float(d["mass"]), float(d["C"]), 5.0, 5.0)
hs = np.arange(0.5, 8.01, 0.5)
tp = np.arange(4, 18.01, 1.0)
P = np.zeros((hs.size, tp.size)); Bopt = np.zeros_like(P)
for j, t in enumerate(tp):
    b, p1 = best_damping(h, 1.0, t)       # linear model: optimum damping independent of Hs
    Bopt[:, j] = b
    P[:, j] = p1 * hs**2                  # power scales with Hs^2
np.savez("data/power_matrix.npz", hs=hs, tp=tp, P=P, Bopt=Bopt)
cw = P[0] / wave_power_per_metre(hs[0], tp)  # capture width [m]
print("Capture width ratio (CW / diameter) by Tp:", np.round(cw / 10, 2))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
im = ax[0].pcolormesh(tp, hs, P / 1e3, shading="nearest", cmap="viridis")
fig.colorbar(im, ax=ax[0], label="mean absorbed power [kW] (unconstrained linear)")
ax[0].set_xlabel("Tp [s]"); ax[0].set_ylabel("Hs [m]"); ax[0].set_title("Power matrix")
ax[1].plot(tp, cw / 10, "o-"); ax[1].set_xlabel("Tp [s]")
ax[1].set_ylabel("capture width ratio (CW / D)"); ax[1].grid(alpha=.3)
ax[1].set_title("Hydrodynamic efficiency")
fig.tight_layout(); fig.savefig("figures/02_power_matrix.png", dpi=150)
