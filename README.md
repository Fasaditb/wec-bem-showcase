# Wave-energy point absorber: from BEM to annual energy

A compact, tested Python study of a heaving floating cylinder used as a wave-energy
converter. It goes from boundary-element hydrodynamics to irregular-sea power, real
metocean data, and a fast surrogate for design exploration.

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_hydrodynamics.py` | Capytaine BEM: added mass, radiation damping, excitation force, heave RAO |
| 2 | `scripts/02_power_matrix.py` | JONSWAP sea states, PTO damping optimised per peak period, power matrix and capture width |
| 3 | `scripts/03_annual_energy.py` | NOAA NDBC buoy 46050 (off Newport, Oregon): sea-state occurrence, mean power, annual energy, capacity factor |
| 4 | `scripts/04_surrogate.py` | Radial-basis-function surrogate over (radius, draft), trained on 32 BEM runs, checked on 8 held-out runs |

## Key results (R = 5 m, draft = 5 m baseline)
- **Verification:** radiation damping from the radiation problem matches the damping implied by
  the excitation force (Haskind relation) to within **2%** of peak. Long-wave limits
  (|F3| -> rho g A_wp, RAO -> 1) are recovered. These are unit tests.
- Heave natural period is about **5.6 s**. The capture width ratio peaks at **0.38** at Tp = 6 s and falls
  to about 0.2 at Tp = 10 s. That is a mismatch with Oregon swell, which the design study addresses.
- **Two sites, same device** (NOAA NDBC, 2019-2023, unconstrained linear power):

  | Site | Sea states | Median Hs / Tp | Mean power | Annual energy | Capacity factor at 100 kW |
  |---|---|---|---|---|---|
  | 46050, off Newport, Oregon | 53,261 | 2.0 m / 10.8 s | **62 kW** | ~540 MWh | 48% |
  | 42001, central Gulf of Mexico | 27,014 | 1.0 m / 5.9 s | **16.5 kW** | ~145 MWh | 16% |

  The Gulf's short waves sit right at the buoy's 5.6 s heave resonance, yet it produces about
  4 times less power. Absorbed power scales with Hs^2, so wave height beats tuning. In Oregon the
  limit is the opposite: long swell well above resonance, so a deeper or heavier body (or
  reactive control) is the next design step.
- **Surrogate:** held-out error in mean absorbed power **under 1%** (max), and it answers in microseconds instead of seconds
  per BEM design. Power per displaced tonne is highest for small, shallow-draft bodies.

![hydrodynamics](figures/01_hydrodynamics.png)
![power matrix](figures/02_power_matrix.png)
![surrogate](figures/04_surrogate.png)

## Method
- **BEM:** Capytaine 3, deep water, closed cylinder mesh with an internal lid to remove irregular frequencies.
- **Dynamics:** single-DOF heave, `[-w^2 (m + A33) + i w (B33 + B_pto) + C33] X = F3`.
- **Sea states:** JONSWAP (gamma = 3.3) normalised so that 4 sqrt(m0) = Hs. Absorbed power is
  `P = integral of B_pto w^2 |X/a|^2 S(w) dw`.
- **Metocean:** NDBC standard-meteorological files (WVHT, DPD). Missing values (99) are removed.
- **Oregon site (NDBC 46050, 2019-2023, 53,261 sea states; median Hs 2.0 m, Tp 10.8 s):**
  mean absorbed power **62 kW** (unconstrained linear), about **540 MWh/yr**. With a 100 kW rated
  PTO: 48 kW mean, **48% capacity factor**, 421 MWh/yr.
- **Surrogate:** Latin-hypercube design of experiments, thin-plate-spline RBF on scaled inputs.

## Limitations (deliberate, for a first model)
Linear potential flow. No viscous drag, motion or force limits, or mooring. Heave only, deep water.
Unconstrained linear power overestimates real output, which is why step 3 also reports results
with rated-power caps. Natural next steps: viscous drag linearisation, stroke limits, a mooring
model (e.g. MoorPy), and time-domain validation.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=.   # Windows (cmd);  export PYTHONPATH=.  on macOS/Linux
pytest -q tests
python scripts/01_hydrodynamics.py
python scripts/02_power_matrix.py
python scripts/03_annual_energy.py 46050 2019 2023   # downloads NOAA data once
python scripts/04_surrogate.py
```

Built with AI-assisted coding (Claude). Every result is checked against physics (Haskind relation,
long-wave limits) and automated tests.
