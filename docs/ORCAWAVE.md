# Native OrcaWave interchange

Use a licensed OrcaWave installation and the matching OrcFxAPI Python wheel shipped
under its OrcFxAPI/Python folder. Check both the wrapper and the active DLL with
`python -c "import OrcFxAPI as o, importlib.metadata as m; print(m.version('OrcFxAPI'), o.DLLVersion())"`.
The development check used wrapper 12.0.0 and DLL 12.0a. A successful import alone
does not establish licence availability. Install this checkout with its
`orcawave` extra for ANYfileIO and ANYgeometry pressure support.

```python
from anyhydro import orcawave as ow

# Illustrative 8 m x 4 m box, 1 m draft. Supply your own mesh and inertia.
model = ow.create_model("box.gdf", "box.owd", periods_s=[4, 6, 8],
                        headings_deg=[0, 90], radii_m=[1.3, 2.4, 2.6],
                        cog_z_m=-0.3, depth_m=30)
results = ow.solve_model(model, "box.owr")
motions = ow.read_raos(results)
fixed = ow.read_pressures(results, body_id=0, heading_degrees=90)
total = ow.read_pressures(results, body_id=0, heading_degrees=90,
                          composition="total_with_source_motion")
```

## Model boundary

Pass a full unsymmetrised WAMIT GDF in metres (ULEN 1, ISX and ISY zero)
or a full HydroPanelMesh in the OrcaWave frame with free surface at z=0.
The latter writes an adjacent GDF using verified outward-wound triangles
and quadrilaterals. Keep the GDF at its original path. The model references
that file. Existing outputs are refused. A GDF can remain after a later failure.

Creation uses the OrcaWave SI free-floating body defaults, with explicit panel
pressures and intermediate output. Mass and horizontal CG follow displacement.
Supply three diagonal radii about CG in metres and CG elevation relative to the
free surface. Omit depth for deep water. Headings are wave propagation angles
in degrees from +x toward +y. Review the native inputs before engineering use.
For other inertia, symmetry, damping or multibody settings, prepare the model
in OrcaWave and pass its .owd directly to solve_model. This calls Calculate
with one thread and requires calculation completion before saving results.

## Import conventions

- read_raos reads a single SI (m, te, kN) body with physical panel geometry.
  It requests global zero as the reporting origin. The returned raos array
  uses heading, period, DOF, then real/imaginary pair. Surge, sway, heave are
  m/m and roll, pitch, yaw are rad/m. The mesh is a display of body panels only.
- read_pressures selects an included body index and exact heading using the
  ANYfileIO reader and ANYhydro geometry checks. The bank stores increasing
  angular frequencies, radians and Pa per metre of incident amplitude.
  Total includes the source motion. Do not add its radiation contribution again.
  If pressure output was disabled, solve again with it enabled. RAOs alone
  cannot reconstruct those pressures.
- Both use exp(-i omega t) and retain source SHA-256 and provider version.

Run the optional licensed regression by setting ANYHYDRO_TEST_ORCAWAVE=1 and
running `python -m pytest tests/test_orcawave_native.py`. This small synthetic
box checks interchange, not mesh convergence or scientific qualification.
For OrcaFlex vessel types see [the separate exporter](ORCAFLEX_EXPORT.md).
