"""Step 3: annual energy at NDBC buoy 46050 (Stonewall Bank, off Newport, Oregon).

Run on a computer with normal internet access; it downloads NOAA data once.
Usage: python scripts/03_annual_energy.py [station] [first_year] [last_year]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from wecbem.metocean import download, read_stdmet

station = sys.argv[1] if len(sys.argv) > 1 else "46050"
y0, y1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (2019, 2023)
import pandas as pd
df = pd.concat([read_stdmet(download(station, y)) for y in range(y0, y1 + 1)], ignore_index=True)
print(f"{len(df)} sea-state records, {y0}-{y1}; median Hs {df.hs.median():.2f} m, median Tp {df.tp.median():.1f} s")

m = np.load("data/power_matrix.npz")
interp = RegularGridInterpolator((m["hs"], m["tp"]), m["P"], bounds_error=False, fill_value=None)
hs_c = df.hs.clip(m["hs"].min(), m["hs"].max()); tp_c = df.tp.clip(m["tp"].min(), m["tp"].max())
p = interp(np.column_stack([hs_c, tp_c]))
for rated_kw in [None, 500, 250, 100]:
    pc = p if rated_kw is None else np.minimum(p, rated_kw * 1e3)
    mean_kw = pc.mean() / 1e3
    label = "no cap" if rated_kw is None else f"rated {rated_kw} kW"
    cf = "" if rated_kw is None else f", capacity factor {mean_kw/rated_kw:.0%}"
    print(f"{label:>14}: mean {mean_kw:7.1f} kW, annual energy {mean_kw*8.766:7.0f} MWh{cf}")

fig, ax = plt.subplots(figsize=(7, 5))
h = ax.hist2d(df.tp, df.hs, bins=[np.arange(2, 22, 1), np.arange(0, 9, 0.5)], cmin=1, cmap="Blues")
fig.colorbar(h[3], ax=ax, label="records")
ax.set_xlabel("Tp [s]"); ax.set_ylabel("Hs [m]")
ax.set_title(f"NDBC {station} sea states {y0}-{y1}")
fig.tight_layout(); fig.savefig(f"figures/03_scatter_{station}.png", dpi=150)
