"""The ``hydro`` provider, called directly on small saved data sets."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from anyhydro import assemble_hydro_dataset, load_hydro_dataset, save_hydro_dataset
from anyhydro.capytaine_backend import _with_kochin_export
from anyhydro.errors import SchemaError
from anyhydro.fixtures import make_fixture_bodies, make_fixture_request, make_two_body_fixture
from anyhydro.green_function import solve_wavenumber
from anyhydro.hydrostatic_contract import HYDROSTATIC_CONTRACT_ATTR, HydrostaticContract, attach_hydrostatic_contract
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
    assert made["headings_deg"] == pytest.approx([45.0, 90.0]) and made["headings_total"] == 3
    assert made["bodies_total"] == 2 and made["dofs_total"] == 12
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


def _plain_set(request=None):
    body = make_fixture_bodies()[0]
    request = request or make_fixture_request()
    n_omega, n_dir = len(request.omegas), len(request.wave_directions)
    base = assemble_hydro_dataset(
        [body], request, added_mass=np.zeros((n_omega, 6, 6)), radiation_damping=np.zeros((n_omega, 6, 6)),
        excitation_force=np.zeros((n_omega, n_dir, 6)), hydrostatic_stiffness=np.zeros((6, 6)),
        rotation_center=[body.rotation_center], center_of_mass=[body.center_of_mass],
        center_of_buoyancy=[body.center_of_mass])
    return base, request


def _drift_set():
    base, request = _plain_set()
    n_omega, n_dir = len(request.omegas), len(request.wave_directions)
    theta = 2.0 * np.pi * np.arange(720) / 720
    wavenumbers = [solve_wavenumber(float(w), request.gravity, request.water_depth) for w in request.omegas]
    dofs = [str(value) for value in base["radiating_dof"].values]
    diffraction = np.ones((n_omega, n_dir, 720)) * (np.cos(theta) + 0.5j)
    base = _with_kochin_export(base, request, np.zeros((n_omega, 6, 720), complex), diffraction, theta,
                               dofs, dofs, wavenumbers, "indirect")
    motions = xr.DataArray(np.zeros((n_omega, n_dir, 6), complex), dims=("omega", "wave_direction", "radiating_dof"),
                           coords={name: base[name].values for name in ("omega", "wave_direction", "radiating_dof")})
    owner = far_field_mean_drift(base, motions, {"source": "fixed"})
    return owner, request


def test_far_field_drift_matches_the_owner(session, tmp_path):
    owner, request = _drift_set()
    n_omega = len(request.omegas)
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
    check = pytest.importorskip("anyxmcp.check")
    assert check.check_target("hydro", "anyhydro.mcp_provider:provider") == []


def test_drift_carries_its_own_qualification_and_amplitude_power(session, tmp_path):
    owner, _ = _drift_set()
    owner.attrs["qualification_status"] = "qualified"
    save_hydro_dataset(owner, tmp_path / "drift.nc")
    made = session.call("wave_loads", {"path": "drift.nc", "quantity": "mean_drift_far_field", "limit": 1})
    assert made["block_qualification"] == "unqualified" and made["qualification_status"] == "qualified"
    assert made["per"] == "unit wave amplitude squared"
    assert session.call("summary", {"path": "drift.nc"})["mean_drift_qualification"] == "unqualified"
    linear = session.call("wave_loads", {"path": "set.nc", "quantity": "excitation_force", "limit": 1})
    assert linear["per"] == "unit wave amplitude"
    assert "amplitude squared" in provider().guide


@pytest.mark.parametrize("derivative", ["TOTAL", "INCREMENTAL_ABOUT_EQUILIBRIUM"])
def test_stiffness_returns_the_declared_contract(session, tmp_path, derivative):
    base = make_two_body_fixture()
    contract = HydrostaticContract(
        role="BUOYANCY_ONLY", force_basis="GENERALIZED_DOF", stiffness_derivative=derivative,
        bodies=tuple(str(value) for value in base["body"].values), baseline_wrench=None,
        provenance={"source": "test"}, full_source=None)
    save_hydro_dataset(attach_hydrostatic_contract(base, contract), tmp_path / "c.nc")
    query = {"path": "c.nc", "quantity": "hydrostatic_stiffness", "limit": 1}
    for made in (session.call("coefficients", query), session.call("summary", {"path": "c.nc"})):
        found = made["hydrostatic_contract"]
        assert found["declared"] and found["stiffness_derivative"] == derivative
        assert found["role"] == "BUOYANCY_ONLY" and found["binding_matches_dataset"] is True
    bare = session.call("coefficients", {**query, "path": "set.nc"})["hydrostatic_contract"]
    assert bare["declared"] is False


@pytest.mark.parametrize("environment", [
    {"water_depth": -30, "rho": 0, "g": -1},
    {"water_depth": "deep", "rho": 1025, "g": 9.81},
    {"water_depth": 100, "rho": "1025", "g": 9.81},
    {"rho": 1025},
    {"water_depth": 10**400, "rho": 1025, "g": 9.81},
    [1, 2, 3],
])
def test_an_invalid_environment_is_flagged_not_reported(session, tmp_path, environment):
    data = make_two_body_fixture()
    data.attrs["wave_environment"] = json.dumps(environment)
    save_hydro_dataset(data, tmp_path / "env.nc")
    made = session.call("summary", {"path": "env.nc"})
    assert made["environment"] is None and "invalid" in made["environment_note"]
    assert "invalid" in session.call("validate", {"path": "env.nc"})["environment_note"]


def test_summary_pages_headings(session):
    made = session.call("summary", {"path": "set.nc", "limit": 2, "offset": 1})
    assert made["headings_total"] == 3 and made["headings_deg"] == pytest.approx([45.0, 90.0])
    made = session.call("summary", {"path": "set.nc", "limit": 1})
    assert made["headings_deg"] == [0.0]


def test_an_exact_stored_frequency_is_found(session, tmp_path):
    request = dataclasses.replace(make_fixture_request(), omegas=(0.4, 0.4000001))
    save_hydro_dataset(_plain_set(request)[0], tmp_path / "close.nc")
    for omega in (0.4, 0.4000001):
        made = session.call("coefficients", {"path": "close.nc", "quantity": "added_mass",
                                             "omega_rad_s": omega, "limit": 1})
        assert made["items"][0]["omega_rad_s"] == omega
    with pytest.raises(ValueError) as caught:
        session.call("coefficients", {"path": "close.nc", "quantity": "added_mass", "omega_rad_s": 0.40000005})
    assert caught.value.code == "NOT_ON_GRID"
    with pytest.raises(ValueError) as caught:
        session.call("coefficients", {"path": "close.nc", "quantity": "added_mass", "omega_rad_s": 10**400})
    assert caught.value.code == "BAD_ARGUMENTS"


def test_long_provenance_does_not_make_pages_unreadable(session, tmp_path):
    base = make_two_body_fixture()
    contract = HydrostaticContract(
        role="BUOYANCY_ONLY", force_basis="GENERALIZED_DOF", stiffness_derivative="TOTAL",
        bodies=tuple(str(value) for value in base["body"].values), baseline_wrench=None,
        provenance={"source": "test"} | {f"run/heading-{n:04d}/input.dat": "0" * 64 for n in range(700)}, full_source=None)
    save_hydro_dataset(attach_hydrostatic_contract(base, contract), tmp_path / "long.nc")
    query = {"path": "long.nc", "quantity": "hydrostatic_stiffness", "limit": 1}
    for made in (session.call("coefficients", query), session.call("summary", {"path": "long.nc", "limit": 1})):
        assert len(json.dumps(made)) < 10_000
        assert made["hydrostatic_contract"]["provenance"]["omitted_characters"] > 50_000
        assert made["hydrostatic_contract"]["role"] == "BUOYANCY_ONLY"


def test_an_empty_drift_block_is_not_declared(session, tmp_path):
    data = make_two_body_fixture()
    data.attrs["mean_drift_far_field"] = "null"
    save_hydro_dataset(data, tmp_path / "null.nc")
    assert session.call("summary", {"path": "null.nc"})["mean_drift_qualification"] == "not declared"


def test_nested_provenance_is_returned(session, tmp_path):
    base = make_two_body_fixture()
    provenance = {"source": "solver export", "run": {"inputs": ["body.gdf", "solver.in"]}}
    contract = HydrostaticContract(
        role="BUOYANCY_ONLY", force_basis="GENERALIZED_DOF", stiffness_derivative="TOTAL",
        bodies=tuple(str(value) for value in base["body"].values), baseline_wrench=None,
        provenance={"source": "solver export"}, full_source=None)
    data = attach_hydrostatic_contract(base, contract)
    stored = json.loads(data.attrs[HYDROSTATIC_CONTRACT_ATTR])
    data.attrs[HYDROSTATIC_CONTRACT_ATTR] = json.dumps({**stored, "provenance": provenance})
    save_hydro_dataset(data, tmp_path / "n.nc")
    made = session.call("summary", {"path": "n.nc"})
    assert json.loads(json.dumps(made))["hydrostatic_contract"]["provenance"] == provenance


@pytest.mark.parametrize("text", ["N/A", "", "[1]", "3"])
@pytest.mark.parametrize("name", ["mean_drift_far_field", "reference_transformations", "wave_environment"])
def test_a_placeholder_attribute_breaks_no_read(session, tmp_path, name, text):
    data = make_two_body_fixture()
    data.attrs[name] = text
    try:
        save_hydro_dataset(data, tmp_path / "text.nc")
    except SchemaError:
        pytest.skip("the owner refuses this set")
    assert json.dumps(session.call("summary", {"path": "text.nc"}), allow_nan=False)


def test_a_number_that_decodes_to_infinity_breaks_no_read(session, tmp_path):
    data = make_two_body_fixture()
    data.attrs["wave_environment"] = '{"water_depth": 1e400, "rho": 1025, "g": 9.81}'
    save_hydro_dataset(data, tmp_path / "inf.nc")
    made = session.call("summary", {"path": "inf.nc"})
    assert json.dumps(made, allow_nan=False) and made["environment"] is None


def test_summary_pages_bodies(session):
    whole = session.call("summary", {"path": "set.nc"})
    first, second = (session.call("summary", {"path": "set.nc", "limit": 1, "offset": n}) for n in (0, 1))
    assert first["bodies"] + second["bodies"] == whole["bodies"] and first["bodies_total"] == 2
    assert whole["dofs_total"] == sum(len(body["enabled_dofs"]) for body in whole["bodies"]) == 12
