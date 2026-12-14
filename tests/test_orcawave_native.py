"""Portable coverage of native boundaries without an Orcina licence."""
from types import SimpleNamespace

import numpy as np
import pytest

from anyhydro import orcawave as ow


def test_native_raos_without_pressure(monkeypatch, tmp_path):
    path = tmp_path / "source.owr"
    path.write_bytes(b"results")
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [np.nan]*3])
    d = SimpleNamespace(state=2, UnitsSystem="SI", LengthUnits="m", MassUnits="te", ForceUnits="kN",
                        NumberOfBodies=1, periods=[3.], headings=[90.], WaterDepth=1e307,
                        hydrostaticResults=[dict(mass=3., centreOfMass=[1., 2., 3.])],
                        GetData=lambda *_: "body", LoadResults=lambda _: None,
                        panelGeometry=[dict(panelType=0, vertices=points), dict(panelType=1)])
    def motions(origin):
        assert origin == [[0., 0., 0.]]
        return np.full((1, 1, 6), 1+2j)
    d.displacementRAOsRelativeTo = motions
    api = SimpleNamespace(Diffraction=lambda: d, DLLVersion=lambda: "12.0a",
                          DiffractionState=SimpleNamespace(CalculationComplete=2))
    monkeypatch.setattr(ow, "_api", lambda: api)
    result = ow.read_raos(path)
    assert result["raos"] == [[[[1., -2.]] * 6]]
    assert result["body"]["mass_kg"] == 3000
    assert result["body"]["display_mesh"]["triangles"] == [[0, 1, 2]]
    assert result["water_depth_m"] is None
    d.NumberOfBodies = 2
    with pytest.raises(ValueError, match="single body"):
        ow.read_raos(path)
    d.NumberOfBodies = 1
    d.displacementRAOsRelativeTo = lambda _: np.full((1, 1, 6), np.nan)
    with pytest.raises(ValueError, match="RAOs"):
        ow.read_raos(path)
    d.displacementRAOsRelativeTo = motions
    d.LoadResults = lambda _: path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        ow.read_raos(path)


def test_failed_solve_cannot_publish(monkeypatch, tmp_path):
    model = tmp_path / "input.owd"
    model.touch()
    output = tmp_path / "output.owr"
    d = SimpleNamespace(state=1, LoadData=lambda _: None, Calculate=lambda: None)
    api = SimpleNamespace(Diffraction=lambda threadCount: d, DiffractionState=SimpleNamespace(CalculationComplete=2))
    monkeypatch.setattr(ow, "_api", lambda: api)
    with pytest.raises(ValueError, match="incomplete"):
        ow.solve_model(model, output)
    assert not output.exists()
    output.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        ow.solve_model(model, output)
    assert output.read_bytes() == b"preserve"


def test_creation_guards_before_licence(tmp_path):
    mesh = tmp_path / "body.gdf"
    mesh.write_text("half\n1 9.81\n1 0\n")
    options = dict(periods_s=[3.], headings_deg=[0.], radii_m=[1., 1., 1.], cog_z_m=0.)
    for key, bad in (("headings_deg", [0, 360]), ("periods_s", [0]), ("radii_m", [1., 0., 1.]),
                     ("density_kg_m3", 0.), ("depth_m", -3.), ("cog_z_m", float("nan"))):
        with pytest.raises(ValueError):
            ow.create_model(mesh, tmp_path / "out.owd", **{**options, key: bad})
    with pytest.raises(ValueError, match="full GDF"):
        ow.create_model(mesh, tmp_path / "out.owd", **options)

def _box():
    from anyhydro.records import HydroPanelMesh

    panels = []
    # Five wetted faces, subdivided into unit squares with outward winding.
    for origin, u, v, m, n in [
        ((-4, -2, -1), (0, 1, 0), (1, 0, 0), 4, 8),
        ((-4, -2, -1), (1, 0, 0), (0, 0, 1), 8, 1),
        ((4, 2, -1), (-1, 0, 0), (0, 0, 1), 8, 1),
        ((4, -2, -1), (0, 1, 0), (0, 0, 1), 4, 1),
        ((-4, 2, -1), (0, -1, 0), (0, 0, 1), 4, 1),
    ]:
        for i in range(m):
            for j in range(n):
                panels.append([origin + np.array(u)*(i+a) + np.array(v)*(j+b)
                               for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
    return HydroPanelMesh(np.reshape(panels, (-1, 3)), np.arange(224).reshape(-1, 4),
                          [4]*56, "box", True, ("development-box",), "")


def test_mesh_winding_and_protection(tmp_path):
    from dataclasses import replace
    from anyhydro.surfaces import SurfaceSemantics

    box = _box()
    path = tmp_path / "box.gdf"
    lid = SurfaceSemantics("lid", "box", "numerical_lid", "none", "development-box")
    with pytest.raises(ValueError, match="body boundaries"):
        ow._write_mesh(replace(box, surface=lid, mesh_hash=""), path)
    with pytest.raises(ValueError, match="outward"):
        ow._write_mesh(replace(box, outward_normals_verified=False), path)
    ow._write_mesh(box, path)
    np.testing.assert_equal(np.loadtxt(path, skiprows=4), box.vertices)
    with pytest.raises(FileExistsError):
        ow._write_mesh(box, path)


def test_licensed_round_trip(tmp_path, monkeypatch):
    import os

    if os.getenv("ANYHYDRO_TEST_ORCAWAVE") != "1":
        pytest.skip("Set ANYHYDRO_TEST_ORCAWAVE=1 for a licensed development solve")
    import OrcFxAPI as api

    model = ow.create_model(_box(), tmp_path / "model.owd", periods_s=[4., 6., 8.],
                            headings_deg=[0., 90.], radii_m=[1.3, 2.4, 2.6], cog_z_m=-.3, depth_m=30.)
    monkeypatch.chdir(tmp_path.parent)
    result = ow.solve_model(model, tmp_path / "model.owr")
    data = ow.read_raos(result)
    assert data["water_depth_m"] == 30.
    assert data["body"]["mass_kg"] == pytest.approx(32800.)
    assert data["periods_s"] == [4., 6., 8.] and data["headings_deg"] == [0., 90.]
    banks = [ow.read_pressures(result, body_id=0, heading_degrees=90., composition=name)
             for name in ("fixed_diffraction", "total_with_source_motion")]
    d = api.Diffraction(str(result))
    z = np.asarray(data["raos"])
    np.testing.assert_allclose(z[..., 0]+1j*z[..., 1], d.displacementRAOs.conj(), rtol=1e-12, atol=1e-14)
    for bank, raw in zip(banks, [d.panelPressureDiffraction, d.panelPressure]):
        bank.validate_geometry()
        np.testing.assert_allclose(bank.omegas, 2*np.pi/d.periods[::-1])
        np.testing.assert_allclose(bank.responses, raw[1, ::-1].conj()*1000, rtol=1e-12, atol=1e-14)
