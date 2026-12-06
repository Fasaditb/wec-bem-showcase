"""Step 4: a fast surrogate for design exploration (radius, draft) -> performance.

Each BEM design takes tens of seconds; the surrogate answers in microseconds.
Trained on a Latin-hypercube set of BEM runs, checked on held-out BEM runs.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
from scipy.interpolate import RBFInterpolator
from wecbem.hydro import solve_heave, RHO
from wecbem.seastate import best_damping

OMEGA = np.linspace(0.25, 2.0, 30)   # stays within mesh resolution for the largest bodies
SEAS = [(1.5, 8.0), (2.5, 10.0), (4.0, 12.0)]   # representative sea states (Hs, Tp)
WEIGHTS = [0.5, 0.35, 0.15]


def performance(radius, draft):
    """Weighted mean absorbed power [kW] and power per displaced tonne [kW/t]."""
    h = solve_heave(radius, draft, OMEGA, resolution=(6, 20, 8))
    p = sum(w * best_damping(h, hs, tp)[1] for w, (hs, tp) in zip(WEIGHTS, SEAS)) / 1e3
    return p, p / (h.mass / 1e3)


lo, hi = [2.0, 2.0], [8.0, 10.0]
train = qmc.scale(qmc.LatinHypercube(d=2, seed=1).random(32), lo, hi)
test = qmc.scale(qmc.LatinHypercube(d=2, seed=7).random(8), lo, hi)
Ytr = np.array([performance(*x) for x in train])
Yte = np.array([performance(*x) for x in test])

# scale inputs to [0,1] so radius and draft are weighted alike
sx = lambda x: (np.asarray(x) - lo) / (np.array(hi) - lo)
models = [RBFInterpolator(sx(train), Ytr[:, k], kernel="thin_plate_spline", smoothing=1e-6)
          for k in range(2)]
pred = np.column_stack([m(sx(test)) for m in models])
err = np.abs(pred - Yte) / np.abs(Yte)
print("Held-out relative error, mean power: max %.1f%%, mean %.1f%%" % (100*err[:,0].max(), 100*err[:,0].mean()))
print("Held-out relative error, power/tonne: max %.1f%%, mean %.1f%%" % (100*err[:,1].max(), 100*err[:,1].mean()))

R, T = np.meshgrid(np.linspace(*[lo[0], hi[0]], 80), np.linspace(*[lo[1], hi[1]], 80))
grid = np.column_stack([R.ravel(), T.ravel()])
Z = models[1](sx(grid)).reshape(R.shape)
i = np.argmax(Z)
best = {"radius_m": float(R.ravel()[i]), "draft_m": float(T.ravel()[i]), "kW_per_tonne": float(Z.ravel()[i])}
print("Best power per tonne in the design box (surrogate):", best)
json.dump({"train": train.tolist(), "Ytr": Ytr.tolist(), "test": test.tolist(), "Yte": Yte.tolist(),
           "pred": pred.tolist(), "best": best}, open("data/surrogate_results.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
c = ax[0].contourf(R, T, Z, 20, cmap="viridis"); fig.colorbar(c, ax=ax[0], label="kW per tonne displaced")
ax[0].plot(*train.T, "w.", label="BEM training runs"); ax[0].plot(*test.T, "rx", label="BEM held-out")
ax[0].set_xlabel("radius [m]"); ax[0].set_ylabel("draft [m]"); ax[0].legend(fontsize=8)
ax[0].set_title("Surrogate design map")
ax[1].plot(Yte[:, 0], pred[:, 0], "o"); lim = [0, Yte[:, 0].max() * 1.1]
ax[1].plot(lim, lim, "k--"); ax[1].set_xlabel("BEM mean power [kW]"); ax[1].set_ylabel("surrogate [kW]")
ax[1].set_title("Held-out validation"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/04_surrogate.png", dpi=150)
