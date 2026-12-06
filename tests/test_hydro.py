import numpy as np
import pytest
from wecbem.hydro import solve_heave, haskind_damping, rao, RHO, G
from wecbem.seastate import jonswap, absorbed_power


@pytest.fixture(scope="module")
def hydro():
    return solve_heave(radius=5.0, draft=5.0, omega=np.linspace(0.3, 2.0, 12))


def test_haskind_energy_check(hydro):
    """Radiation damping from the radiation problem must match the damping
    implied by the diffraction (excitation) problem: two independent BEM solves."""
    rel = np.abs(haskind_damping(hydro) - hydro.damping) / hydro.damping.max()
    assert rel.max() < 0.05


def test_long_wave_limit(hydro):
    """At long waves the excitation tends to the hydrostatic force rho*g*Awp."""
    assert abs(abs(hydro.excitation[0]) / hydro.stiffness - 1) < 0.15


def test_rao_tends_to_one_in_long_waves(hydro):
    assert abs(abs(rao(hydro)[0]) - 1) < 0.15


def test_jonswap_hs():
    w = np.linspace(0.05, 5, 4000)
    S = jonswap(w, hs=2.5, tp=10)
    assert abs(4 * np.sqrt(np.trapezoid(S, w)) - 2.5) < 1e-6


def test_power_positive_and_zero_without_pto(hydro):
    assert absorbed_power(hydro, 2, 9, 0.0) == 0.0
    assert absorbed_power(hydro, 2, 9, 2e5) > 0


def test_ndbc_parser(tmp_path):
    from wecbem.metocean import read_stdmet, occurrence
    f = tmp_path / "x.txt"
    f.write_text(
        "#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS  TIDE\n"
        "#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC   mi    ft\n"
        "2023 01 01 00 00 270  5.0  6.0  2.00 10.00  7.00 280 1015.0  10.0  11.0   8.0 99.0 99.00\n"
        "2023 01 01 01 00 270  5.0  6.0 99.00 99.00 99.00 999 1015.0  10.0  11.0   8.0 99.0 99.00\n"
        "2023 01 01 02 00 270  5.0  6.0  3.00 12.00  8.00 280 1015.0  10.0  11.0   8.0 99.0 99.00\n")
    df = read_stdmet(f)
    assert len(df) == 2  # the missing-data row is dropped
    occ = occurrence(df, np.arange(0, 5, 1.0), np.arange(0, 20, 2.0))
    assert abs(occ.sum() - 1) < 1e-12
