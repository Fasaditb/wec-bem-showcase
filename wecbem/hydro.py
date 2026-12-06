"""Boundary-element hydrodynamics of a floating vertical cylinder (heave only).

Uses Capytaine (open-source BEM) in deep water. Returns frequency-domain
coefficients per metre of wave amplitude, in SI units.
"""
from dataclasses import dataclass
import numpy as np
import capytaine as cpt

RHO = 1025.0  # seawater density, kg/m^3
G = 9.81


@dataclass
class HeaveHydro:
    omega: np.ndarray        # rad/s
    added_mass: np.ndarray   # A33, kg
    damping: np.ndarray      # B33 (radiation), N s/m
    excitation: np.ndarray   # complex F3/amplitude, N/m
    mass: float              # body mass = displaced mass, kg
    stiffness: float         # hydrostatic C33, N/m
    radius: float
    draft: float


def make_body(radius: float, draft: float, resolution=(8, 24, 10)):
    """Closed vertical cylinder, centre at the waterline, cut at z=0."""
    mesh = cpt.mesh_vertical_cylinder(
        length=2 * draft, radius=radius, center=(0, 0, 0), resolution=resolution
    ).immersed_part()
    # an internal lid at the waterplane removes BEM "irregular frequencies"
    with np.errstate(invalid="ignore"):  # small bodies: helper returns z=0, which is fine
        lid = mesh.generate_lid(z=mesh.lowest_lid_position(omega_max=3.0))
    body = cpt.FloatingBody(mesh=mesh, lid_mesh=lid, dofs=cpt.rigid_body_dofs(rotation_center=(0, 0, 0)),
                            center_of_mass=(0, 0, -draft / 2), name="cyl")
    body = body.with_only_dofs(["Heave"])
    return body


def solve_heave(radius=5.0, draft=5.0, omega=None, resolution=(8, 24, 10)) -> HeaveHydro:
    if omega is None:
        omega = np.linspace(0.2, 2.5, 40)
    body = make_body(radius, draft, resolution)
    solver = cpt.BEMSolver()
    problems = [cpt.RadiationProblem(body=body, radiating_dof="Heave", omega=w, rho=RHO, g=G)
                for w in omega]
    problems += [cpt.DiffractionProblem(body=body, wave_direction=0.0, omega=w, rho=RHO, g=G)
                 for w in omega]
    results = solver.solve_all(problems, progress_bar=False)
    ds = cpt.assemble_dataset(results, hydrostatics=False)
    sel = dict(radiating_dof="Heave", influenced_dof="Heave")
    A = ds["added_mass"].sel(**sel).values.squeeze()
    B = ds["radiation_damping"].sel(**sel).values.squeeze()
    F = (ds["Froude_Krylov_force"] + ds["diffraction_force"]).sel(
        influenced_dof="Heave", wave_direction=0.0).values.squeeze()
    area = np.pi * radius**2
    return HeaveHydro(omega=np.asarray(omega), added_mass=A, damping=B, excitation=F,
                      mass=RHO * area * draft, stiffness=RHO * G * area,
                      radius=radius, draft=draft)


def rao(h: HeaveHydro, pto_damping: float = 0.0) -> np.ndarray:
    """Complex heave response per metre of wave amplitude (m/m)."""
    w = h.omega
    Z = -w**2 * (h.mass + h.added_mass) + 1j * w * (h.damping + pto_damping) + h.stiffness
    return h.excitation / Z


def haskind_damping(h: HeaveHydro) -> np.ndarray:
    """Radiation damping predicted from excitation force alone (deep water,
    axisymmetric body): B33 = k*omega*|F3|^2 / (2 rho g^2). An energy check."""
    k = h.omega**2 / G
    return k * h.omega * np.abs(h.excitation) ** 2 / (2 * RHO * G**2)
