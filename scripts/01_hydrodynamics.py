"""Step 1: BEM coefficients and heave RAO for a 10 m diameter, 5 m draft cylinder."""
import numpy as np
import matplotlib.pyplot as plt
from wecbem.hydro import solve_heave, haskind_damping, rao

h = solve_heave(radius=5.0, draft=5.0, omega=np.linspace(0.2, 2.5, 47))
np.savez("data/hydro_R5_T5.npz", omega=h.omega, A=h.added_mass, B=h.damping, F=h.excitation,
         mass=h.mass, C=h.stiffness)

err = np.abs(haskind_damping(h) - h.damping).max() / h.damping.max()
wn = np.sqrt(h.stiffness / (h.mass + np.interp(1.0, h.omega, h.added_mass)))
print(f"Haskind energy check: max error {100*err:.2f}% of peak damping")
print(f"Heave natural period ~ {2*np.pi/wn:.1f} s")

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
ax[0, 0].plot(h.omega, h.added_mass / h.mass); ax[0, 0].set_ylabel("A33 / mass")
ax[0, 1].plot(h.omega, h.damping / 1e3, label="radiation problem")
ax[0, 1].plot(h.omega, haskind_damping(h) / 1e3, "--", label="Haskind (from excitation)")
ax[0, 1].set_ylabel("B33 [kN s/m]"); ax[0, 1].legend()
ax[1, 0].plot(h.omega, np.abs(h.excitation) / h.stiffness)
ax[1, 0].set_ylabel("|F3| / (rho g Awp)")
for b in [0, 1e5, 3e5, 1e6]:
    ax[1, 1].plot(h.omega, np.abs(rao(h, b)), label=f"PTO {b/1e3:.0f} kN s/m")
ax[1, 1].set_ylabel("|heave RAO| [m/m]"); ax[1, 1].legend()
for a in ax.flat:
    a.set_xlabel("omega [rad/s]"); a.grid(alpha=.3)
fig.suptitle("Floating cylinder R = 5 m, draft = 5 m (Capytaine BEM, deep water)")
fig.tight_layout(); fig.savefig("figures/01_hydrodynamics.png", dpi=150)
