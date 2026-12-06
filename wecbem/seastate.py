"""Wave spectra and spectral (linear, frequency-domain) power estimates."""
import numpy as np

from .hydro import HeaveHydro, rao, RHO, G


def jonswap(omega, hs, tp, gamma=3.3):
    """One-sided JONSWAP spectrum S(omega) [m^2 s/rad], scaled so 4*sqrt(m0) = hs."""
    wp = 2 * np.pi / tp
    sigma = np.where(omega <= wp, 0.07, 0.09)
    pm = omega**-5 * np.exp(-1.25 * (wp / omega) ** 4)
    peak = gamma ** np.exp(-((omega - wp) ** 2) / (2 * sigma**2 * wp**2))
    s = pm * peak
    m0 = np.trapezoid(s, omega)
    return s * (hs / 4) ** 2 / m0


def absorbed_power(h: HeaveHydro, hs, tp, pto_damping, gamma=3.3):
    """Mean absorbed power [W] of a linear PTO damper in irregular waves."""
    S = jonswap(h.omega, hs, tp, gamma)
    X = rao(h, pto_damping)
    return np.trapezoid(pto_damping * h.omega**2 * np.abs(X) ** 2 * S, h.omega)


def wave_power_per_metre(hs, tp, gamma=3.3):
    """Deep-water incident wave energy flux [W/m]: rho g^2 Hs^2 Te / (64 pi),
    with energy period Te ~ 0.9 Tp for JONSWAP gamma=3.3."""
    te = 0.9 * tp
    return RHO * G**2 * hs**2 * te / (64 * np.pi)


def best_damping(h: HeaveHydro, hs, tp, grid=None):
    """PTO damping that maximises absorbed power for one sea state."""
    if grid is None:
        grid = np.logspace(3, 7, 60)
    p = np.array([absorbed_power(h, hs, tp, b) for b in grid])
    i = int(np.argmax(p))
    return grid[i], p[i]
