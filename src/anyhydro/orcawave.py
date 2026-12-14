"""Optional licensed OrcaWave bridge. No Orcina imports at package startup."""
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
import os
import tempfile

import numpy as np

from .records import HydroPanelMesh


def _api():
    try:
        import OrcFxAPI
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install OrcaWave and its matching OrcFxAPI Python wheel") from exc
    return OrcFxAPI


def _path(path, suffix, *, new=False):
    path = Path(path).absolute()
    if path.suffix.lower() != suffix:
        raise ValueError(f"Expected {suffix} file")
    if new and os.path.lexists(path):
        raise FileExistsError(path)
    if not new and not path.is_file():
        raise FileNotFoundError(path)
    return path


def _save(output, save):
    # Keep the final name unavailable until the vendor write succeeds.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / output.name
        save(str(staged))
        if not staged.stat().st_size:
            raise ValueError("Empty OrcaWave output")
        if os.name == "nt":
            staged.rename(output)  # Windows rename refuses replacement
        else:
            os.link(staged, output)
    return output


def _axis(values, *, heading=False):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a non-empty finite wave grid")
    if not heading and np.any(a <= 0):
        raise ValueError("Periods must be positive")
    if len(np.unique(a % 360 if heading else a)) != len(a):
        raise ValueError("Duplicate wave grid entries")
    return a.tolist()


def _write_mesh(mesh, output):
    mesh = replace(mesh)  # recheck the immutable record and its content hash
    if mesh.surface is not None and (mesh.surface.surface_kind != "body_boundary"
                                     or mesh.surface.primary_hydrodynamics != "potential_flow"
                                     or mesh.surface.viscous_correction != "none"):
        raise ValueError("Only uncorrected potential-flow body boundaries can be exported")
    if not mesh.outward_normals_verified or np.any(mesh.face_sizes > 4):
        raise ValueError("GDF export requires outward-verified triangles and quadrilaterals")

    def write(path):
        with open(path, "x", encoding="ascii") as stream:
            stream.write(f"ANYhydro {mesh.mesh_hash}\n1 9.80665\n0 0\n{len(mesh.faces)}\n")
            for face, size in zip(mesh.faces, mesh.face_sizes):
                indices = face if size == 4 else face[[0, 1, 2, 2]]
                np.savetxt(stream, mesh.vertices[indices], fmt="%.17g")

    return _save(_path(output, ".gdf", new=True), write)


def create_model(mesh, output, *, periods_s, headings_deg, radii_m, cog_z_m, depth_m=None, density_kg_m3=None):
    """Write a free-floating single-body .owd referencing a full metre GDF.

    A HydroPanelMesh creates a companion GDF beside the model. A supplied
    GDF remains at its original location. OrcaWave obtains mass and horizontal
    CG from displacement. Radii are
    principal x/y/z radii about the CG, with axes aligned to the model.
    """
    output = _path(output, ".owd", new=True)
    periods = _axis(periods_s)
    headings = _axis(headings_deg, heading=True)
    radii = np.asarray(radii_m, dtype=float)
    if (radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii <= 0)
            or not np.isfinite(cog_z_m)):
        raise ValueError("Provide three positive finite radii and a finite CG height")
    if depth_m is not None and not (0 < depth_m < np.inf):
        raise ValueError("Depth must be positive and finite or None")
    if density_kg_m3 is not None and not (0 < density_kg_m3 < np.inf):
        raise ValueError("Water density must be positive and finite")
    if isinstance(mesh, HydroPanelMesh):
        mesh = _write_mesh(mesh, output.with_suffix(".gdf"))
    mesh = _path(mesh, ".gdf").resolve()
    with mesh.open("rb") as f:
        f.readline()
        units = f.readline().split()
        symmetry = f.readline().split()
    if not units or float(units[0]) != 1 or symmetry[:2] != [b"0", b"0"]:
        raise ValueError("Expected a full GDF with ULEN=1 and no symmetry")
    d = _api().Diffraction()
    d.UnitsSystem = "SI"
    if density_kg_m3 is not None:
        d.WaterDensity = float(density_kg_m3)/1000.0
    d.BodyMeshFormat = "Wamit gdf"
    d.BodyMeshSymmetry = "None"
    d.BodyMeshFileName = str(mesh)
    d.OutputPanelPressures = "Yes"
    d.OutputIntermediateResults = "Yes"
    d.WavesReferredToBy = "period (s)"
    d.PeriodOrFrequency = periods
    d.WaveHeading = headings
    if depth_m is not None:
        d.WaterDepth = float(depth_m)
    d.BodyCentreOfMassZRelativeToFreeSurface = float(cog_z_m)
    d.BodyRadiiOfGyrationOriginType = "Centre of mass"
    for i, axis in enumerate("xyz"):
        getattr(d, "BodyRadiiOfGyrationR" + axis)[i] = float(radii[i])
    return _save(output, d.SaveData)


def _complete(api, d):
    if d.state != api.DiffractionState.CalculationComplete:
        raise ValueError("OrcaWave calculation is incomplete")


def solve_model(model, output):
    """Calculate an existing .owd with one OrcaWave thread and save .owr."""
    model = _path(model, ".owd")
    output = _path(output, ".owr", new=True)
    api = _api()
    d = api.Diffraction(threadCount=1)
    d.LoadData(str(model))
    d.Calculate()
    _complete(api, d)
    return _save(output, d.SaveResults)


def read_pressures(path, *, body_id, heading_degrees, composition="fixed_diffraction"):
    """Select a physical pressure bank in Pa/m, exp(-i omega t)."""
    from anyfileio.orcawave import read_orcawave_pressure
    from .orcawave_pressure import import_pressure_bank

    doc = read_orcawave_pressure(_path(path, ".owr"), api=_api())
    return import_pressure_bank(doc, body_id=body_id, heading_degrees=heading_degrees,
                                composition=composition)


def _display_mesh(geometry):
    positions, triangles = [], []
    if geometry is None:
        raise ValueError("OrcaWave panel geometry unavailable")
    for panel in geometry:
        if panel["panelType"] != 0:
            continue
        points = panel["vertices"]
        if np.isnan(points[3]).all() or np.array_equal(points[3], points[2]):
            points = points[:3]
        if not np.isfinite(points).all():
            raise ValueError("Invalid panel vertices")
        i = len(positions)
        positions.extend(points.tolist())
        triangles.append([i, i+1, i+2])
        if len(points) == 4:
            triangles.append([i, i+2, i+3])
    if not triangles:
        raise ValueError("No body panels to display")
    return dict(positions=positions, triangles=triangles)


def _digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_raos(path):
    """Read single-body displacement RAOs about global zero, independent of pressures."""
    path = _path(path, ".owr")
    digest = _digest(path)
    api = _api()
    d = api.Diffraction()
    d.LoadResults(str(path))
    _complete(api, d)
    if (d.UnitsSystem, d.LengthUnits, d.MassUnits, d.ForceUnits) != ("SI", "m", "te", "kN"):
        raise ValueError("Expected SI m, te, kN results")
    if d.NumberOfBodies != 1:
        raise ValueError("RAO import requires a single body")
    periods = _axis(d.periods)
    headings = _axis(d.headings, heading=True)
    z = np.asarray(d.displacementRAOsRelativeTo([[0., 0., 0.]]))
    if z.shape != (len(headings), len(periods), 6) or not np.isfinite(z).all():
        raise ValueError("Missing or invalid six-DOF displacement RAOs")
    h = d.hydrostaticResults[0]
    mass = float(h["mass"]) * 1000
    cg = np.asarray(h["centreOfMass"])
    depth = float(d.WaterDepth)
    if not (0 < mass < np.inf and cg.shape == (3,) and np.isfinite(cg).all() and depth > 0):
        raise ValueError("Invalid OrcaWave hydrostatics or depth")
    body = dict(name=str(d.GetData("BodyName", 0)), mass_kg=mass, centre_of_mass_m=cg.tolist(),
                display_mesh=_display_mesh(d.panelGeometry))
    if _digest(path) != digest:
        raise ValueError("OrcaWave file changed during import")
    return dict(body=body, periods_s=periods, headings_deg=headings,
                raos=np.stack((z.real, -z.imag), axis=-1).tolist(),
                dofs=["surge", "sway", "heave", "roll", "pitch", "yaw"],
                phasor="exp(-i omega t)", units=["m/m"]*3 + ["rad/m"]*3,
                reporting_origin_m=[0., 0., 0.], water_depth_m=None if depth >= 1e300 else depth,
                source_sha256=digest, provider_version=str(api.DLLVersion()))
