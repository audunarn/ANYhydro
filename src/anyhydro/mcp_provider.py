"""ANYhydro operations for the ``anyxmcp`` provider contract, version 1.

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
     "summary": "Read excitation (complex, per m wave amplitude) or mean drift (per amplitude squared)",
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
    "heading is the direction of propagation from +X toward +Y. Excitation is per unit wave amplitude and "
    "linear in it (N/m, N.m/m); mean drift is per unit amplitude squared (N/m^2, N.m/m^2): multiply by "
    "a^2. Matrix entry [influenced, radiating] = load on the first from motion of the second; cross-body "
    "terms are included; no dry mass is stored. hydrostatic_contract says what the stiffness means "
    "(role, force basis, derivative). qualification_status (and block_qualification for drift) says what "
    "the data may be used for; reading confers none."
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
            if ok:
                try:
                    ok = math.isfinite(value)
                except OverflowError:  # an integer beyond float64
                    ok = False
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

    matches = [index for index, value in enumerate(stored) if gap(value) == 0.0]
    if len(matches) != 1:  # no single exact value: match within the tolerance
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
    """A stored JSON attribute as plain data; ``None`` if it is not JSON."""

    import json

    try:
        return _plain(json.loads(value) if isinstance(value, str) else value)
    except ValueError:
        return None


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _bounded(value: Any) -> Any:
    """``value``, or its length when it is too long to repeat on every page."""

    import json

    value = _plain(value)
    try:
        size = len(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return {"note": "cannot be shown; read it from the file"}
    return value if size <= 4000 else {"omitted_characters": size, "note": "too long to show; read it from the file"}


def _drift_block(attrs: Mapping[str, Any]) -> Mapping[str, Any]:
    block = _json_attr(attrs["mean_drift_far_field"])
    return block if isinstance(block, Mapping) else {}


def _environment(attrs: Mapping[str, Any]) -> tuple[dict | None, str | None]:
    """The stored wave environment, or why none is reported.  The owner validates it from schema 1.3 only."""

    if attrs.get("wave_environment") is None:
        return None, "water depth, density and gravity are not stored in this data set"
    try:
        stored = _json_attr(attrs["wave_environment"])
        depth, rho, g = stored["water_depth"], stored["rho"], stored["g"]
        depth = math.inf if depth == "inf" else depth
        for value in (depth, rho, g):
            if isinstance(value, (str, bool)) or not float(value) > 0:
                raise ValueError(value)
        if not (math.isfinite(rho) and math.isfinite(g)) or (depth == math.inf and stored["water_depth"] != "inf"):
            raise ValueError("not finite")
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, (f"the stored wave_environment is invalid and not reported: "
                      f"{str(attrs['wave_environment'])[:200]}")
    return {"water_depth_m": "inf" if depth == math.inf else float(depth),
            "rho_kg_m3": float(rho), "gravity_m_s2": float(g)}, None


def _content_hash(dataset: Any) -> str | None:
    from .hashing import dataset_content_hash

    try:
        return dataset_content_hash(dataset)
    except ValueError:  # an attribute holds a number that JSON cannot carry
        return None


def _hydrostatic_contract(dataset: Any) -> dict:
    """What the stored stiffness means, as declared by its producer."""

    from .hydrostatic_contract import (HYDROSTATIC_CONTRACT_ATTR, hydrostatic_contract_binding_matches,
                                       read_hydrostatic_contract)

    if HYDROSTATIC_CONTRACT_ATTR not in dataset.attrs:
        return {"declared": False, "note": "no hydrostatic contract is stored: role, force basis, derivative "
                                           "semantics and whether weight is included are not declared"}
    stored = read_hydrostatic_contract(dataset).to_json()
    stored.pop("source_binding", None)
    return {"declared": True, **{name: _bounded(value) for name, value in stored.items()},
            "binding_matches_dataset": hydrostatic_contract_binding_matches(dataset)}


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
        environment, note = _environment(dataset.attrs)
        if environment is None and dataset.attrs.get("wave_environment") is not None:
            made["environment_note"] = note
        try:
            validate_for_time_domain(dataset)
        except TimeDomainAdmissionError as error:
            made.update(time_domain_ready=False, time_domain_error=str(error))
        return made

    def _summary(self, arguments: dict) -> dict:
        dataset = self._load(arguments["path"])
        attrs = dataset.attrs
        omegas = [float(value) for value in dataset["omega"].values]
        headings = [float(value) for value in dataset["wave_direction"].values]
        limit, offset, window = _window(len(omegas), arguments)
        identity = _json_attr(attrs["body_identity"])
        bodies = []
        names = [str(value) for value in dataset["body"].values]
        for index in _window(len(names), arguments)[2]:
            body = names[index]
            entry = {"body_id": body, "enabled_dofs": list(identity[body]["enabled_dofs"])}
            for name in ("rotation_center", "center_of_mass", "center_of_buoyancy"):
                entry[f"{name}_m"] = [float(value) for value in dataset[name].values[index]]
            bodies.append(entry)
        environment, environment_note = _environment(attrs)
        made = {
            "bodies": bodies,
            "bodies_total": len(names),
            "dofs_total": int(dataset["influenced_dof"].size),
            "dof_names": "<body_id>::<enabled dof>",
            "frequencies": {"total": len(omegas), "offset": offset, "limit": limit,
                            "omega_rad_s": [omegas[index] for index in window]},
            "headings_deg": [math.degrees(headings[index]) for index in _window(len(headings), arguments)[2]],
            "headings_total": len(headings),
            "environment": environment,
            "variables": sorted(str(name) for name in dataset.data_vars),
            "schema_version": attrs["schema_version"],
            "qualification_status": attrs["qualification_status"],
            "source": {name: str(attrs[name]) for name in
                       ("backend", "backend_version", "backend_commit", "created_utc", "request_hash")},
            "content_hash": _content_hash(dataset),
        }
        if environment is None:
            made["environment_note"] = environment_note
        if "hydrostatic_stiffness" in dataset.data_vars:
            made["hydrostatic_contract"] = _hydrostatic_contract(dataset)
        if "mean_drift_far_field" in attrs:
            made["mean_drift_qualification"] = _drift_block(attrs).get("qualification", "not declared")
        for name in ("coefficient_frames", "reference_transformations"):
            if name in attrs:
                made[name] = _bounded(_json_attr(attrs[name]))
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
        if quantity == "hydrostatic_stiffness":
            made["hydrostatic_contract"] = _hydrostatic_contract(dataset)
        if "coefficient_frames" in dataset.attrs:
            made["coefficient_frames"] = _bounded(_json_attr(dataset.attrs["coefficient_frames"]))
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
        made = {"quantity": quantity, "total": total, "offset": offset, "limit": limit, "items": items,
                "qualification_status": dataset.attrs["qualification_status"]}
        if quantity != "mean_drift_force":
            made["per"] = ("unit wave amplitude squared" if quantity == "mean_drift_far_field"
                           else "unit wave amplitude")
        if quantity == "mean_drift_force":
            made["units"] = "not declared by the data-set schema; confirm with the producer"
        elif quantity == "mean_drift_far_field":
            meta = _json_attr(dataset.attrs["mean_drift_far_field"])
            made["method"] = meta["method"]
            made["block_qualification"] = meta.get("qualification", "not declared")
            made["motions_source"] = meta["motions"].get("source")
            made["yaw_reference_m"] = meta["yaw_reference"]
        if "coefficient_frames" in dataset.attrs:
            made["coefficient_frames"] = _bounded(_json_attr(dataset.attrs["coefficient_frames"]))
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
