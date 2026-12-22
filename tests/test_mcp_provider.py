"""The ``hydro`` provider, called directly on small saved data sets."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from anyhydro import assemble_hydro_dataset, load_hydro_dataset, save_hydro_dataset
from anyhydro.capytaine_backend import _with_kochin_export
from anyhydro.fixtures import make_fixture_bodies, make_fixture_request, make_two_body_fixture
from anyhydro.green_function import solve_wavenumber
from anyhydro.mcp_provider import provider
from anyhydro.mean_drift import far_field_mean_drift

ALPHA = "fixture-body-alpha"


@pytest.fixture()
def session(tmp_path):
    save_hydro_dataset(make_two_body_fixture(), tmp_path / "set.nc")
    return provider().open({"resolve_read": lambda path: tmp_path / path})


def test_summary_and_validate(session, tmp_path):
    made = session.call("summary", {"path": "set.nc", "limit": 2, "offset": 1})
    assert made["frequencies"] == {"total": 5, "offset": 1, "limit": 2, "omega_rad_s": [0.7, 1.1]}
    assert made["headings_deg"] == pytest.approx([0.0, 45.0, 90.0])
    assert [body["body_id"] for body in made["bodies"]][0] == ALPHA and len(made["dofs"]) == 12
    assert made["qualification_status"] == "development_fixture" and made["environment"] is None
    assert session.call("validate", {"path": "set.nc"})["time_domain_ready"] is True
    save_hydro_dataset(make_two_body_fixture(include_added_mass_infinite=False), tmp_path / "noinf.nc")
    assert session.call("validate", {"path": "noinf.nc"})["time_domain_ready"] is False


def test_coefficients_match_the_reader(session, tmp_path):
    owner = load_hydro_dataset(tmp_path / "set.nc")
    made = session.call("coefficients", {"path": "set.nc", "quantity": "added_mass", "omega_rad_s": 1.1,
                                         "influenced_dof": f"{ALPHA}::heave", "radiating_dof": "pitch"})
    assert made["total"] == 2
    first = made["items"][0]
    assert first["value"] == float(owner["added_mass"].sel(
        omega=1.1, influenced_dof=f"{ALPHA}::heave", radiating_dof=f"{ALPHA}::pitch"))
    assert first["unit"] == "kg.m" and first["omega_rad_s"] == 1.1
    page = session.call("coefficients", {"path": "set.nc", "quantity": "hydrostatic_stiffness",
                                         "limit": 3, "offset": 2})
    assert page["total"] == 144 and len(page["items"]) == 3
    assert page["items"][0]["value"] == float(owner["hydrostatic_stiffness"].values[0, 2])


def test_excitation_matches_the_reader(session, tmp_path):
    owner = load_hydro_dataset(tmp_path / "set.nc")["excitation_force"].values[1, 1, 2]
    made = session.call("wave_loads", {"path": "set.nc", "quantity": "excitation_force", "omega_rad_s": 0.7,
                                       "heading_deg": 405.0, "dof": f"{ALPHA}::heave"})
    item = made["items"][0]
    assert complex(item["real"], item["imag"]) == complex(owner)
    assert item["amplitude"] == abs(complex(owner)) and item["unit"] == "N/m"


def test_far_field_drift_matches_the_owner(session, tmp_path):
    body = make_fixture_bodies()[0]
    request = make_fixture_request()
    n_omega, n_dir = len(request.omegas), len(request.wave_directions)
    base = assemble_hydro_dataset(
        [body], request, added_mass=np.zeros((n_omega, 6, 6)), radiation_damping=np.zeros((n_omega, 6, 6)),
        excitation_force=np.zeros((n_omega, n_dir, 6)), hydrostatic_stiffness=np.zeros((6, 6)),
        rotation_center=[body.rotation_center], center_of_mass=[body.center_of_mass],
        center_of_buoyancy=[body.center_of_mass])
    theta = 2.0 * np.pi * np.arange(720) / 720
    wavenumbers = [solve_wavenumber(float(w), request.gravity, request.water_depth) for w in request.omegas]
    dofs = [str(value) for value in base["radiating_dof"].values]
    diffraction = np.ones((n_omega, n_dir, 720)) * (np.cos(theta) + 0.5j)
    base = _with_kochin_export(base, request, np.zeros((n_omega, 6, 720), complex), diffraction, theta,
                               dofs, dofs, wavenumbers, "indirect")
    motions = xr.DataArray(np.zeros((n_omega, n_dir, 6), complex), dims=("omega", "wave_direction", "radiating_dof"),
                           coords={name: base[name].values for name in ("omega", "wave_direction", "radiating_dof")})
    owner = far_field_mean_drift(base, motions, {"source": "fixed"})
    save_hydro_dataset(owner, tmp_path / "drift.nc")
    made = session.call("wave_loads", {"path": "drift.nc", "quantity": "mean_drift_far_field", "heading_deg": 0,
                                       "dof": "surge", "limit": 2})
    assert made["total"] == n_omega and made["motions_source"] == "fixed"
    assert made["items"][0]["value"] == float(owner["mean_drift_far_field"].values[0, 0, 0]) != 0.0
    assert session.call("summary", {"path": "drift.nc"})["environment"]["water_depth_m"] == request.water_depth


@pytest.mark.parametrize("name, arguments, code", [
    ("summary", {"path": "set.nc", "surprise": 1}, "BAD_ARGUMENTS"),
    ("coefficients", {"path": "set.nc", "quantity": "added_mass", "limit": True}, "BAD_ARGUMENTS"),
    ("coefficients", {"path": "set.nc", "quantity": "added_mass", "omega_rad_s": 0.9}, "NOT_ON_GRID"),
    ("coefficients", {"path": "set.nc", "quantity": "added_mass", "radiating_dof": "spin"}, "UNKNOWN_DOF"),
    ("wave_loads", {"path": "set.nc", "quantity": "mean_drift_force"}, "NOT_STORED"),
])
def test_refusals(session, name, arguments, code):
    with pytest.raises(ValueError) as caught:
        session.call(name, arguments)
    assert caught.value.code == code


def test_other_formats_and_broken_sets_are_refused(session, tmp_path):
    (tmp_path / "x.pkl").write_bytes(b"\x80\x04K\x01.")
    with pytest.raises(ValueError) as caught:
        session.call("summary", {"path": "x.pkl"})
    assert caught.value.code == "UNSUPPORTED_FORMAT"
    xr.Dataset({"a": (("n",), np.zeros(2))}).to_netcdf(tmp_path / "bad.nc", engine="scipy")
    assert session.call("validate", {"path": "bad.nc"})["valid"] is False
    with pytest.raises(ValueError) as caught:
        session.call("summary", {"path": "bad.nc"})
    assert caught.value.code == "INVALID_DATASET"


def test_conforms_to_the_host():
    check = pytest.importorskip("anymcp.check")
    assert check.check_target("hydro", "anyhydro.mcp_provider:provider") == []
