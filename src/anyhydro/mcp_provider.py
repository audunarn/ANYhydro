"""ANYhydro operations for the ``anymcp`` provider contract, version 1.

Reads a saved canonical hydrodynamic data set (the NetCDF-3 file written by
``save_hydro_dataset``): summary, validation, added mass, damping, stiffness,
wave excitation and mean drift.  Nothing is solved, converted, interpolated or
written, and no other file format is opened.

This module is transport-neutral data plus a session object: it imports no MCP
or LLM library and nothing of the host.  numpy, xarray and the data-set
readers are used only when an operation runs.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

_MAX_FILE_BYTES = 256 * 1024 * 1024
_ROTATIONS = ("roll", "pitch", "yaw")
_MATRICES = ("added_mass", "radiation_damping", "radiation_damping_far_field",
             "added_mass_infinite", "hydrostatic_stiffness")
_LOADS = ("excitation_force", "froude_krylov_force", "diffraction_force",
          "mean_drift_force", "mean_drift_far_field")
# (translation-translation, one rotation as column, one rotation as row, both rotations)
_MASS_UNITS = ("kg", "kg.m", "kg.m", "kg.m^2")
_DAMPING_UNITS = ("kg/s", "kg.m/s", "kg.m/s", "kg.m^2/s")
_MATRIX_UNITS = {
    "added_mass": _MASS_UNITS,
    "added_mass_infinite": _MASS_UNITS,
    "radiation_damping": _DAMPING_UNITS,
    "radiation_damping_far_field": _DAMPING_UNITS,
    "hydrostatic_stiffness": ("N/m", "N/rad", "N.m/m", "N.m/rad"),
}


class ProviderError(ValueError):
    """A typed refusal."""

    def __init__(self, code: str, message: str, path: str | None = None,
                 details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.path = path
        self.details = dict(details or {})


def _schema(properties: dict, required: tuple = ()) -> dict:
    return {"type": "object", "additionalProperties": False, "properties": properties,
            "required": list(required)}


_PATH = {"type": "string", "description": "ANYhydro NetCDF data set (.nc) under the server root"}
_PAGE = {
    "limit": {"type": "integer", "minimum": 1, "maximum": 500, "description": "rows returned, default 50"},
    "offset": {"type": "integer", "minimum": 0, "description": "rows skipped, default 0"},
}
_OMEGA = {"type": "number", "exclusiveMinimum": 0,
          "description": "a stored frequency, rad/s (no interpolation); omit for all"}
_DOF = "body-qualified 'body::dof' or plain dof (surge sway heave roll pitch yaw, all bodies); omit for all"

_OPERATIONS = (
    {"name": "summary", "effect": "read",
     "summary": "Bodies, DOFs, frequencies, headings, depth, source and variables of a saved data set",
     "input_schema": _schema({"path": _PATH, **_PAGE}, ("path",))},
    {"name": "validate", "effect": "read",
     "summary": "Check a saved data set against the canonical schema and time-domain admission",
     "input_schema": _schema({"path": _PATH}, ("path",))},
    {"name": "coefficients", "effect": "read",
     "summary": "Read added mass, radiation damping or hydrostatic stiffness entries with units",
     "input_schema": _schema({
         "path": _PATH,
         "quantity": {"type": "string", "enum": list(_MATRICES), "description": "matrix to read"},
         "omega_rad_s": _OMEGA,
         "influenced_dof": {"type": "string", "description": _DOF},
         "radiating_dof": {"type": "string", "description": _DOF},
         **_PAGE,
     }, ("path", "quantity"))},
    {"name": "wave_loads", "effect": "read",
     "summary": "Read excitation (complex, per m wave amplitude) or mean drift by frequency, heading, DOF",
     "input_schema": _schema({
         "path": _PATH,
         "quantity": {"type": "string", "enum": list(_LOADS), "description": "load to read"},
         "omega_rad_s": _OMEGA,
         "heading_deg": {"type": "number",
                         "description": "a stored heading (propagation from +X toward +Y), deg; omit for all"},
         "dof": {"type": "string", "description": _DOF},
         **_PAGE,
     }, ("path", "quantity"))},
)

_GUIDE = (
    "Saved ANYhydro data sets (NetCDF-3 .nc) only; no diffraction run, no conversion of WAMIT, HAMS or "
    "OrcaWave files, no interpolation, nothing written. Start with hydro.summary, then hydro.coefficients "
    "or hydro.wave_loads. SI units, +Z up, mean surface z=0, x(t)=Re{X exp(-i w t)}, omega in rad/s, "
    "heading is the direction of propagation from +X toward +Y. Loads are per unit wave amplitude "
    "(excitation N/m, drift N/m^2). Matrix entry [influenced, radiating] = load on the first from motion "
    "of the second; cross-body terms are included; no dry mass is stored. qualification_status says what "
    "the data may be used for; reading it confers none."
)


def _check(name: str, schema: Mapping[str, Any], arguments: Any) -> dict:
    if not isinstance(arguments, Mapping):
        raise ProviderError("BAD_ARGUMENTS", "arguments must be an object")
    properties = schema["properties"]
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ProviderError("BAD_ARGUMENTS", f"{name}: unknown argument(s) {', '.join(unknown)}")
    missing = [key for key in schema["required"] if key not in arguments]
    if missing:
        raise ProviderError("BAD_ARGUMENTS", f"{name}: missing argument(s) {', '.join(missing)}")
    for key, value in arguments.items():
        spec = properties[key]
        kind = spec["type"]
        if kind == "string":
            ok = isinstance(value, str) and bool(value)
        else:
            types = int if kind == "integer" else (int, float)
            ok = isinstance(value, types) and not isinstance(value, bool)
            if ok and isinstance(value, float):
                ok = math.isfinite(value)
        if ok and "enum" in spec:
            ok = value in spec["enum"]
        if ok and "minimum" in spec:
            ok = value >= spec["minimum"]
        if ok and "maximum" in spec:
            ok = value <= spec["maximum"]
        if ok and "exclusiveMinimum" in spec:
            ok = value > spec["exclusiveMinimum"]
        if not ok:
            raise ProviderError("BAD_ARGUMENTS", f"$.{key}: invalid value {str(value)[:80]!r}", f"$.{key}")
    return dict(arguments)


def _window(total: int, arguments: Mapping[str, Any]) -> tuple[int, int, range]:
    limit, offset = arguments.get("limit", 50), arguments.get("offset", 0)
    return limit, offset, range(min(offset, total), min(offset + limit, total))


def _dofs(axis: list, wanted: str | None, argument: str) -> list[tuple[int, str]]:
    """Positions on a DOF axis selected by a full key or a plain DOF name."""

    found = [(index, key) for index, key in enumerate(axis)
             if wanted is None or key == wanted or key.split("::")[1] == wanted]
    if not found:
        raise ProviderError("UNKNOWN_DOF", f"no DOF {wanted!r}", f"$.{argument}", {"dofs": axis})
    return found


def _on_grid(stored: list[float], wanted: float, tolerance: float, what: str,
             period: float | None = None, shown: Any = float) -> int:
    def gap(value: float) -> float:
        return abs(math.remainder(value - wanted, period)) if period else abs(value - wanted)

    matches = [index for index, value in enumerate(stored) if gap(value) <= tolerance]
    if len(matches) != 1:
        nearest = sorted(stored, key=gap)[:5]
        raise ProviderError("NOT_ON_GRID", f"{what} does not name exactly one stored value; nothing is interpolated",
                            details={"nearest_stored": [shown(value) for value in nearest]})
    return matches[0]


def _frequencies(dataset: Any, arguments: Mapping[str, Any]) -> list[tuple[int, float]]:
    stored = [float(value) for value in dataset["omega"].values]
    if "omega_rad_s" not in arguments:
        return list(enumerate(stored))
    wanted = float(arguments["omega_rad_s"])
    index = _on_grid(stored, wanted, 1e-6 * wanted, f"omega {wanted} rad/s")
    return [(index, stored[index])]


def _json_attr(value: Any) -> Any:
    import json

    return json.loads(value) if isinstance(value, str) else value


class _Session:
    def __init__(self, context: Mapping[str, Any]) -> None:
        self._context = context

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict:
        schema = next((item["input_schema"] for item in _OPERATIONS if item["name"] == name), None)
        if schema is None:
            raise ProviderError("UNKNOWN_OPERATION", f"no operation {name!r}")
        return getattr(self, "_" + name)(_check(name, schema, arguments))

    def close(self) -> None:
        pass

    def _load(self, path: str) -> Any:
        from .errors import PersistenceError, SchemaError
        from .persistence import load_hydro_dataset

        file = self._context["resolve_read"](path)
        if file.stat().st_size > _MAX_FILE_BYTES:
            raise ProviderError("FILE_TOO_LARGE", f"the file is over {_MAX_FILE_BYTES} bytes", "$.path")
        with file.open("rb") as stream:
            magic = stream.read(4)
        # Classic NetCDF holds typed arrays only: no objects, links or external files.
        if magic not in (b"CDF\x01", b"CDF\x02"):
            raise ProviderError("UNSUPPORTED_FORMAT", "not a NetCDF-3 data set", "$.path")
        try:
            return load_hydro_dataset(file)
        except SchemaError as error:
            raise ProviderError("INVALID_DATASET", str(error), "$.path") from error
        except PersistenceError as error:
            raise ProviderError("UNREADABLE_FILE", str(error), "$.path") from error

    def _validate(self, arguments: dict) -> dict:
        from .errors import TimeDomainAdmissionError
        from .schema import validate_for_time_domain

        try:
            dataset = self._load(arguments["path"])
        except ProviderError as error:
            if error.code != "INVALID_DATASET":
                raise
            return {"valid": False, "error": str(error)}
        made = {"valid": True, "schema_version": dataset.attrs["schema_version"],
                "qualification_status": dataset.attrs["qualification_status"], "time_domain_ready": True}
        try:
            validate_for_time_domain(dataset)
        except TimeDomainAdmissionError as error:
            made.update(time_domain_ready=False, time_domain_error=str(error))
        return made

    def _summary(self, arguments: dict) -> dict:
        from .hashing import dataset_content_hash

        dataset = self._load(arguments["path"])
        attrs = dataset.attrs
        omegas = [float(value) for value in dataset["omega"].values]
        headings = [float(value) for value in dataset["wave_direction"].values]
        limit, offset, window = _window(len(omegas), arguments)
        identity = _json_attr(attrs["body_identity"])
        bodies = []
        for index, body in enumerate(str(value) for value in dataset["body"].values):
            entry = {"body_id": body, "enabled_dofs": list(identity[body]["enabled_dofs"])}
            for name in ("rotation_center", "center_of_mass", "center_of_buoyancy"):
                entry[f"{name}_m"] = [float(value) for value in dataset[name].values[index]]
            bodies.append(entry)
        environment = attrs.get("wave_environment")
        if environment is not None:
            environment = _json_attr(environment)
            depth = environment["water_depth"]
            environment = {"water_depth_m": depth if depth == "inf" else float(depth),
                           "rho_kg_m3": float(environment["rho"]), "gravity_m_s2": float(environment["g"])}
        made = {
            "bodies": bodies,
            "dofs": [str(value) for value in dataset["influenced_dof"].values],
            "frequencies": {"total": len(omegas), "offset": offset, "limit": limit,
                            "omega_rad_s": [omegas[index] for index in window]},
            "headings_deg": [math.degrees(value) for value in headings],
            "environment": environment,
            "variables": sorted(str(name) for name in dataset.data_vars),
            "schema_version": attrs["schema_version"],
            "qualification_status": attrs["qualification_status"],
            "source": {name: str(attrs[name]) for name in
                       ("backend", "backend_version", "backend_commit", "created_utc", "request_hash")},
            "content_hash": dataset_content_hash(dataset),
        }
        if environment is None:
            made["environment_note"] = "water depth, density and gravity are not stored in this data set"
        for name in ("coefficient_frames", "reference_transformations"):
            if name in attrs:
                made[name] = _json_attr(attrs[name])
        return made

    def _coefficients(self, arguments: dict) -> dict:
        dataset = self._load(arguments["path"])
        quantity = arguments["quantity"]
        if quantity not in dataset.data_vars:
            raise ProviderError("NOT_STORED", f"the data set holds no {quantity}", "$.quantity")
        data = dataset[quantity]
        by_frequency = "omega" in data.dims
        if not by_frequency and "omega_rad_s" in arguments:
            raise ProviderError("BAD_ARGUMENTS", f"{quantity} does not depend on frequency", "$.omega_rad_s")
        rows_axis = [str(value) for value in dataset["influenced_dof"].values]
        columns_axis = [str(value) for value in dataset["radiating_dof"].values]
        rows = _dofs(rows_axis, arguments.get("influenced_dof"), "influenced_dof")
        columns = _dofs(columns_axis, arguments.get("radiating_dof"), "radiating_dof")
        frequencies = _frequencies(dataset, arguments) if by_frequency else [(None, None)]
        total = len(frequencies) * len(rows) * len(columns)
        limit, offset, window = _window(total, arguments)
        values = data.values
        units = _MATRIX_UNITS[quantity]
        items = []
        for position in window:
            rest, column = divmod(position, len(columns))
            frequency, row = divmod(rest, len(rows))
            (w_index, omega), (i, influenced), (j, radiating) = frequencies[frequency], rows[row], columns[column]
            kind = 2 * (influenced.split("::")[1] in _ROTATIONS) + (radiating.split("::")[1] in _ROTATIONS)
            item = {"influenced_dof": influenced, "radiating_dof": radiating,
                    "value": float(values[w_index, i, j] if by_frequency else values[i, j]),
                    "unit": units[kind]}
            if by_frequency:
                item["omega_rad_s"] = omega
            items.append(item)
        made = {"quantity": quantity, "total": total, "offset": offset, "limit": limit, "items": items}
        if "source" in data.attrs:
            made["source"] = str(data.attrs["source"])
        if "coefficient_frames" in dataset.attrs:
            made["coefficient_frames"] = _json_attr(dataset.attrs["coefficient_frames"])
        return made

    def _wave_loads(self, arguments: dict) -> dict:
        dataset = self._load(arguments["path"])
        quantity = arguments["quantity"]
        if quantity not in dataset.data_vars:
            raise ProviderError("NOT_STORED", f"the data set holds no {quantity}", "$.quantity")
        axis_name = "drift_dof" if quantity == "mean_drift_far_field" else "influenced_dof"
        axis = [str(value) for value in dataset[axis_name].values]
        dofs = _dofs(axis, arguments.get("dof"), "dof")
        frequencies = _frequencies(dataset, arguments)
        stored = [float(value) for value in dataset["wave_direction"].values]
        headings = list(enumerate(stored))
        if "heading_deg" in arguments:
            index = _on_grid(stored, math.radians(arguments["heading_deg"]), 1e-6,
                             f"heading {arguments['heading_deg']} deg", 2.0 * math.pi, math.degrees)
            headings = [(index, stored[index])]
        total = len(frequencies) * len(headings) * len(dofs)
        limit, offset, window = _window(total, arguments)
        values = dataset[quantity].transpose("omega", "wave_direction", axis_name).values
        items = []
        for position in window:
            rest, d = divmod(position, len(dofs))
            f, h = divmod(rest, len(headings))
            (w_index, omega), (h_index, heading), (i, dof) = frequencies[f], headings[h], dofs[d]
            value = values[w_index, h_index, i]
            item = {"omega_rad_s": omega, "heading_deg": math.degrees(heading), "dof": dof}
            if value.dtype.kind == "c":
                number = complex(value)
                item.update(real=number.real, imag=number.imag, amplitude=abs(number),
                            phase_rad=math.atan2(number.imag, number.real))
            else:
                item["value"] = float(value)
            rotation = dof.split("::")[1] in _ROTATIONS
            if quantity == "mean_drift_far_field":
                item["unit"] = "N.m/m^2" if rotation else "N/m^2"
            elif quantity != "mean_drift_force":
                item["unit"] = "N.m/m" if rotation else "N/m"
            items.append(item)
        made = {"quantity": quantity, "total": total, "offset": offset, "limit": limit, "items": items}
        if quantity == "mean_drift_force":
            made["units"] = "not declared by the data-set schema; confirm with the producer"
        elif quantity == "mean_drift_far_field":
            meta = _json_attr(dataset.attrs["mean_drift_far_field"])
            made["method"] = meta["method"]
            made["motions_source"] = meta["motions"].get("source")
            made["yaw_reference_m"] = meta["yaw_reference"]
        if "coefficient_frames" in dataset.attrs:
            made["coefficient_frames"] = _json_attr(dataset.attrs["coefficient_frames"])
        return made


class _Provider:
    contract = 1
    domain = "hydro"
    summary = "Read saved hydrodynamic data sets: coefficients, excitation and mean drift"
    guide = _GUIDE
    operations = _OPERATIONS

    @property
    def version(self) -> str:
        from . import __version__

        return __version__

    def open(self, context: Mapping[str, Any]) -> _Session:
        return _Session(context)


def provider() -> _Provider:
    return _Provider()
