"""D121 projection of NHANES tables that the caller has already read."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

from bran_nhanes_joint_labs_v1 import FIELDS as CANONICAL21


SCHEMA = "bran-liver-stiffness-source-d121-v1"
ERROR = "bran_liver_stiffness_source_d121_invalid"

_DEMO = (
    "SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU",
)
_DEMO_J = _DEMO + ("WTMEC2YR",)
_DEMO_L = _DEMO
_CBC = (
    "SEQN", "LBXHCT", "LBXHGB", "LBXMCHSI", "LBXMC", "LBXMCVSI",
    "LBXPLTSI", "LBXRBCSI", "LBXRDW", "LBXWBCSI",
)
_CBC_L = _CBC + ("WTPH2YR",)
_BIOPRO = (
    "SEQN", "LBXSAL", "LBXSTB", "LBDSTBLC", "LBXSBU", "LBXSC3SI",
    "LBXSCLSI", "LBXSCR", "LBXSGL", "LBXSKSI", "LBXSTP", "LBXSNASI",
)
_BIOPRO_L = _BIOPRO + ("WTPH2YR",)
_BMX = ("SEQN", "BMXBMI")
_GHB = ("SEQN", "LBXGH")
_GHB_L = _GHB + ("WTPH2YR",)
_LUX = (
    "SEQN", "LUAXSTAT", "LUAPNME", "LUANMVGP", "LUXSMED", "LUXSIQR", "LUXCAPM",
)
_ALB_CR_L = ("SEQN", "URDACT", "URXUMA", "URXUCR", "URDUMALC", "URDUCRLC")

COLUMNS = MappingProxyType(
    {
        "J": MappingProxyType(
            {
                "DEMO_J": _DEMO_J,
                "CBC_J": _CBC,
                "BIOPRO_J": _BIOPRO,
                "BMX_J": _BMX,
                "GHB_J": _GHB,
                "LUX_J": _LUX,
            }
        ),
        "L": MappingProxyType(
            {
                "DEMO_L": _DEMO_L,
                "CBC_L": _CBC_L,
                "BIOPRO_L": _BIOPRO_L,
                "BMX_L": _BMX,
                "GHB_L": _GHB_L,
                "LUX_L": _LUX,
                "ALB_CR_L": _ALB_CR_L,
            }
        ),
    }
)

if len(CANONICAL21) != 21:
    raise RuntimeError(ERROR)

_CBC_MAP = (
    ("LBXHCT", "hct"),
    ("LBXHGB", "hemoglobin"),
    ("LBXMCHSI", "mch"),
    ("LBXMC", "mchc"),
    ("LBXMCVSI", "mcv"),
    ("LBXPLTSI", "plt"),
    ("LBXRBCSI", "rbc"),
    ("LBXRDW", "rdw"),
    ("LBXWBCSI", "wbc"),
)
_CHEM_MAP = (
    ("LBXSAL", "albumin"),
    ("LBXSTB", "bilirubin_total"),
    ("LBXSBU", "bun"),
    ("LBXSC3SI", "carbon_dioxide_total"),
    ("LBXSCLSI", "chloride"),
    ("LBXSCR", "creatinine"),
    ("LBXSGL", "glucose"),
    ("LBXSKSI", "potassium"),
    ("LBXSTP", "protein_total"),
    ("LBXSNASI", "sodium"),
)
_J_MINIMUM = MappingProxyType(
    {
        "albumin": 0.3,
        "bilirubin_total": 0.1,
        "bun": 2.0,
        "carbon_dioxide_total": 2.0,
        "chloride": 65.0,
        "creatinine": 0.10,
        "glucose": 2.0,
        "potassium": 1.5,
        "protein_total": 0.3,
        "sodium": 100.0,
    }
)
_L_MINIMUM = MappingProxyType(
    {
        "albumin": 0.2,
        "bilirubin_total": 0.15,
        "bun": 1.4,
        "carbon_dioxide_total": 2.0,
        "chloride": None,
        "creatinine": 0.06,
        "glucose": 2.0,
        "potassium": None,
        "protein_total": 0.2,
        "sodium": None,
    }
)
_L_REVERSE_BRIDGE = MappingProxyType(
    {
        "bun": (0.09386, 1.021),
        "carbon_dioxide_total": (1.37, 1.022),
        "chloride": (9.137, 0.919),
        "glucose": (-0.7821, 0.9669),
        "potassium": (0.2108, 0.923),
        "sodium": (41.95, 0.6983),
        "bilirubin_total": (0.01793, 1.012),
    }
)
_ARRAY_DTYPES = MappingProxyType(
    {
        "values21": np.dtype(np.float64),
        "observed21": np.dtype(np.bool_),
        "age_years": np.dtype(np.float64),
        "female": np.dtype(np.float64),
        "probe_xl": np.dtype(np.float64),
        "bmi": np.dtype(np.float64),
        "cap": np.dtype(np.float64),
        "stiffness": np.dtype(np.float64),
        "hba1c": np.dtype(np.float64),
        "creatinine": np.dtype(np.float64),
        "weight": np.dtype(np.float64),
        "cycle": np.dtype(np.int8),
        "stratum": np.dtype(np.int64),
        "psu": np.dtype(np.int64),
        "eligible": np.dtype(np.bool_),
        "renal_eligible": np.dtype(np.bool_),
        "renal_y": np.dtype(np.float64),
    }
)
_PROXY_TYPE = type(MappingProxyType({}))


def _fail() -> None:
    raise ValueError(ERROR) from None


def _number(value: object) -> float:
    if value is None:
        return math.nan
    if isinstance(value, str):
        token = value.strip()
        if not token or token == ".":
            return math.nan
        try:
            result = float(token)
        except (TypeError, ValueError, OverflowError):
            _fail()
    elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            _fail()
    else:
        _fail()
    if math.isnan(result):
        return math.nan
    if not math.isfinite(result):
        _fail()
    return result


def _integer(value: object, *, required: bool = False) -> int | None:
    number = _number(value)
    if math.isnan(number):
        if required:
            _fail()
        return None
    if not number.is_integer() or number <= 0 or number > (2**53 - 1):
        if required:
            _fail()
        return None
    return int(number)


def _flag(value: object) -> int | None:
    number = _number(value)
    if math.isnan(number):
        return None
    if number not in (0.0, 1.0):
        _fail()
    return int(number)


def _probe(value: object) -> float:
    if value is None:
        return math.nan
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        number = float(value)
        if math.isnan(number):
            return math.nan
        _fail()
    if isinstance(value, bytes):
        try:
            token = value.decode("ascii").strip()
        except UnicodeDecodeError:
            _fail()
    elif isinstance(value, str):
        token = value.strip()
    else:
        _fail()
    if not token:
        return math.nan
    if token == "M":
        return 0.0
    if token == "XL":
        return 1.0
    _fail()


def _optional_positive(value: object) -> float:
    number = _number(value)
    return number if math.isfinite(number) and number > 0.0 else math.nan


def _index_rows(rows: object, columns: tuple[str, ...], roster: set[int]) -> dict[int, Mapping]:
    if type(rows) not in (list, tuple):
        _fail()
    result: dict[int, Mapping] = {}
    expected = set(columns)
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != expected:
            _fail()
        key = _integer(row["SEQN"], required=True)
        if key in result or key not in roster:
            _fail()
        result[key] = row
    return result


def _source_rows(tables: object) -> dict[str, dict[str, object]]:
    if not isinstance(tables, Mapping) or set(tables) != set(COLUMNS):
        _fail()
    indexed: dict[str, dict[str, object]] = {}
    for cycle in ("J", "L"):
        current = tables[cycle]
        if not isinstance(current, Mapping) or set(current) != set(COLUMNS[cycle]):
            _fail()
        demo_name = f"DEMO_{cycle}"
        demo_rows = current[demo_name]
        if type(demo_rows) not in (list, tuple):
            _fail()
        demo_index: dict[int, Mapping] = {}
        expected_demo = set(COLUMNS[cycle][demo_name])
        for row in demo_rows:
            if not isinstance(row, Mapping) or set(row) != expected_demo:
                _fail()
            key = _integer(row["SEQN"], required=True)
            if key in demo_index:
                _fail()
            cycle_code = _integer(row["SDDSRVYR"], required=True)
            if cycle_code != (10 if cycle == "J" else 12):
                _fail()
            stratum = _integer(row["SDMVSTRA"], required=True)
            psu = _integer(row["SDMVPSU"], required=True)
            demo_index[key] = row
        if not demo_index:
            _fail()
        strata: dict[int, set[int]] = {}
        for row in demo_index.values():
            strata.setdefault(_integer(row["SDMVSTRA"], required=True), set()).add(
                _integer(row["SDMVPSU"], required=True)
            )
        if any(len(psus) < 2 for psus in strata.values()):
            _fail()
        roster = set(demo_index)
        component_rows: dict[str, object] = {"DEMO": demo_index}
        for source_component, columns in COLUMNS[cycle].items():
            if source_component == demo_name:
                continue
            component = source_component.rsplit("_", 1)[0]
            component_rows[component] = _index_rows(current[source_component], columns, roster)
        if cycle == "L":
            ghb = component_rows["GHB"]
            for component in ("CBC", "BIOPRO"):
                for key, row in component_rows[component].items():
                    authority = ghb.get(key)
                    if authority is None:
                        continue
                    copied_weight = _number(row["WTPH2YR"])
                    authoritative_weight = _number(authority["WTPH2YR"])
                    if (
                        math.isfinite(copied_weight)
                        and math.isfinite(authoritative_weight)
                        and abs(copied_weight - authoritative_weight) > 1e-8
                    ):
                        _fail()
        indexed[cycle] = component_rows
    return indexed


def _positive_or_nan(value: object) -> float:
    return _optional_positive(value)


def _chemistry_value(cycle: str, field_name: str, raw: object, bilirubin_flag: int | None) -> float:
    source = _number(raw)
    if not math.isfinite(source) or source <= 0.0:
        return math.nan
    if field_name == "bilirubin_total" and bilirubin_flag != 0:
        return math.nan
    minimum = (_J_MINIMUM if cycle == "J" else _L_MINIMUM)[field_name]
    if minimum is not None and source < minimum:
        return math.nan
    if cycle == "L" and field_name in _L_REVERSE_BRIDGE:
        intercept, slope = _L_REVERSE_BRIDGE[field_name]
        converted = intercept + slope * source
        if not math.isfinite(converted) or converted <= 0.0:
            return math.nan
        return converted
    return source


def _uacr_value(row: Mapping | None) -> float | None:
    if row is None:
        return None
    albumin_flag = _flag(row["URDUMALC"])
    creatinine_flag = _flag(row["URDUCRLC"])
    ratio = _number(row["URDACT"])
    albumin = _number(row["URXUMA"])
    urine_creatinine = _number(row["URXUCR"])
    if (
        not math.isfinite(ratio)
        or ratio < 0.0
        or not math.isfinite(albumin)
        or albumin <= 0.0
        or not math.isfinite(urine_creatinine)
        or urine_creatinine < 1.1
        or creatinine_flag != 0
    ):
        return None
    if albumin_flag == 0:
        if albumin < 0.02:
            return None
        return 1.0 if ratio >= 30.0 else 0.0
    if albumin_flag == 1 and albumin < 0.02 and ratio < 30.0:
        return 0.0
    return None


def _cycle_arrays(cycle: str, source: dict[str, object]) -> dict[str, np.ndarray]:
    demo: dict[int, Mapping] = source["DEMO"]
    roster = sorted(demo)
    n = len(roster)
    values21 = np.full((n, len(CANONICAL21)), np.nan, dtype=np.float64)
    observed21 = np.zeros((n, len(CANONICAL21)), dtype=np.bool_)
    index = {field_name: i for i, field_name in enumerate(CANONICAL21)}
    age_years = np.full(n, np.nan, dtype=np.float64)
    female = np.full(n, np.nan, dtype=np.float64)
    probe_xl = np.full(n, np.nan, dtype=np.float64)
    bmi = np.full(n, np.nan, dtype=np.float64)
    cap = np.full(n, np.nan, dtype=np.float64)
    stiffness = np.full(n, np.nan, dtype=np.float64)
    hba1c = np.full(n, np.nan, dtype=np.float64)
    creatinine = np.full(n, np.nan, dtype=np.float64)
    weight = np.zeros(n, dtype=np.float64)
    cycle_codes = np.full(n, 1 if cycle == "J" else 2, dtype=np.int8)
    stratum = np.empty(n, dtype=np.int64)
    psu = np.empty(n, dtype=np.int64)
    eligible = np.zeros(n, dtype=np.bool_)
    renal_eligible = np.zeros(n, dtype=np.bool_)
    renal_y = np.full(n, np.nan, dtype=np.float64)

    for i, key in enumerate(roster):
        demo_row = demo[key]
        age = _number(demo_row["RIDAGEYR"])
        if math.isfinite(age) and age.is_integer() and 0.0 <= age <= 80.0:
            age_years[i] = age
        sex = _number(demo_row["RIAGENDR"])
        if sex == 1.0:
            female[i] = 0.0
        elif sex == 2.0:
            female[i] = 1.0
        stratum[i] = _integer(demo_row["SDMVSTRA"], required=True)
        psu[i] = _integer(demo_row["SDMVPSU"], required=True)
        if cycle == "J":
            weight_value = _number(demo_row["WTMEC2YR"])
        else:
            ghb_row = source["GHB"].get(key)
            weight_value = math.nan if ghb_row is None else _number(ghb_row["WTPH2YR"])
        if math.isfinite(weight_value) and weight_value > 0.0:
            weight[i] = weight_value

        cbc_row = source["CBC"].get(key)
        if cbc_row is not None:
            for code, field_name in _CBC_MAP:
                value = _number(cbc_row[code])
                if not math.isfinite(value) or value < 0.0:
                    continue
                if value == 0.0 and field_name not in ("plt", "wbc"):
                    continue
                if field_name == "wbc" and value >= 400.0:
                    continue
                j = index[field_name]
                values21[i, j] = value
                observed21[i, j] = True

        biopro_row = source["BIOPRO"].get(key)
        bilirubin_flag = None
        if biopro_row is not None:
            bilirubin_flag = _flag(biopro_row["LBDSTBLC"])
            for code, field_name in _CHEM_MAP:
                value = _chemistry_value(cycle, field_name, biopro_row[code], bilirubin_flag)
                if math.isfinite(value):
                    j = index[field_name]
                    values21[i, j] = value
                    observed21[i, j] = True
        cr_index = index["creatinine"]
        if observed21[i, cr_index]:
            creatinine[i] = values21[i, cr_index]

        bmi_row = source["BMX"].get(key)
        if bmi_row is not None:
            bmi[i] = _positive_or_nan(bmi_row["BMXBMI"])
        ghb_row = source["GHB"].get(key)
        if ghb_row is not None:
            hba1c[i] = _positive_or_nan(ghb_row["LBXGH"])

        lux_row = source["LUX"].get(key)
        quality_ok = False
        if lux_row is not None:
            probe_xl[i] = _probe(lux_row["LUAPNME"])
            status = _number(lux_row["LUAXSTAT"])
            count = _integer(lux_row["LUANMVGP"])
            stiffness_value = _positive_or_nan(lux_row["LUXSMED"])
            siqr_value = _number(lux_row["LUXSIQR"])
            cap_value = _positive_or_nan(lux_row["LUXCAPM"])
            if math.isfinite(stiffness_value):
                stiffness[i] = stiffness_value
            if math.isfinite(cap_value):
                cap[i] = cap_value
            quality_ok = (
                status == 1.0
                and count is not None
                and count >= 10
                and math.isfinite(stiffness_value)
                and math.isfinite(siqr_value)
                and siqr_value >= 0.0
                and siqr_value / stiffness_value < 0.30
                and math.isfinite(cap_value)
                and math.isfinite(probe_xl[i])
            )

        age_ok = math.isfinite(age_years[i]) and 20.0 <= age_years[i] <= 79.0
        context_ok = (
            math.isfinite(female[i])
            and math.isfinite(bmi[i])
            and math.isfinite(hba1c[i])
            and math.isfinite(creatinine[i])
        )
        enough_cbc = int(observed21[i, :9].sum()) >= 2
        eligible[i] = weight[i] > 0.0 and age_ok and context_ok and enough_cbc and quality_ok

        if cycle == "L":
            renal_row = source["ALB_CR"].get(key)
            renal_class = _uacr_value(renal_row)
            if eligible[i] and renal_class is not None:
                renal_y[i] = renal_class
                renal_eligible[i] = True

    return {
        "values21": values21,
        "observed21": observed21,
        "age_years": age_years,
        "female": female,
        "probe_xl": probe_xl,
        "bmi": bmi,
        "cap": cap,
        "stiffness": stiffness,
        "hba1c": hba1c,
        "creatinine": creatinine,
        "weight": weight,
        "cycle": cycle_codes,
        "stratum": stratum,
        "psu": psu,
        "eligible": eligible,
        "renal_eligible": renal_eligible,
        "renal_y": renal_y,
    }


def _freeze_array(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    contiguous = np.ascontiguousarray(value, dtype=dtype)
    frozen = np.frombuffer(contiguous.tobytes(), dtype=dtype).reshape(contiguous.shape)
    return frozen


def _support(arrays: Mapping[str, np.ndarray]) -> Mapping[str, bool]:
    eligible = arrays["eligible"]
    cycle = arrays["cycle"]
    primary = int(np.count_nonzero(eligible & (cycle == 1))) >= 200 and int(
        np.count_nonzero(eligible & (cycle == 2))
    ) >= 200
    l_renal = arrays["renal_eligible"] & (cycle == 2)
    renal_count = int(np.count_nonzero(l_renal))
    y = arrays["renal_y"]
    positive = int(np.count_nonzero(l_renal & (y == 1.0)))
    negative = int(np.count_nonzero(l_renal & (y == 0.0)))
    renal = primary and renal_count >= 200 and positive >= 50 and negative >= 50
    return MappingProxyType({"primary": bool(primary), "renal": bool(renal)})


@dataclass(frozen=True, slots=True, repr=False)
class PrivateSource:
    arrays: Mapping[str, np.ndarray] = field(repr=False)
    support: Mapping[str, bool] = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateSource withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: int):
        raise TypeError(ERROR)


def _private(arrays: Mapping[str, np.ndarray]) -> PrivateSource:
    frozen = MappingProxyType(
        {name: _freeze_array(arrays[name], dtype) for name, dtype in _ARRAY_DTYPES.items()}
    )
    result = PrivateSource(frozen, _support(frozen))
    if not validate_private(result):
        _fail()
    return result


def project(tables: object) -> PrivateSource:
    """Project the exact cycle J and L table schemas into an in-memory object without identifiers."""
    try:
        source = _source_rows(tables)
        j = _cycle_arrays("J", source["J"])
        l = _cycle_arrays("L", source["L"])
        arrays = {
            name: np.concatenate((j[name], l[name]), axis=0)
            for name in _ARRAY_DTYPES
        }
        return _private(arrays)
    except Exception:
        _fail()


def validate_private(value: object) -> bool:
    try:
        if type(value) is not PrivateSource:
            return False
        if type(value.arrays) is not _PROXY_TYPE or set(value.arrays) != set(_ARRAY_DTYPES):
            return False
        n = None
        for name, dtype in _ARRAY_DTYPES.items():
            array = value.arrays[name]
            if type(array) is not np.ndarray or array.dtype != dtype or array.flags.writeable:
                return False
            backing = array
            while isinstance(backing, np.ndarray):
                if backing.base is None:
                    return False
                backing = backing.base
            if type(backing) is not bytes:
                return False
            if not array.flags.c_contiguous or array.ndim not in (1, 2):
                return False
            if name in ("values21", "observed21"):
                if array.ndim != 2 or array.shape[1] != 21:
                    return False
                current_n = array.shape[0]
            else:
                if array.ndim != 1:
                    return False
                current_n = array.shape[0]
            if n is None:
                n = current_n
            elif n != current_n:
                return False
        if n is None or n == 0:
            return False

        arrays = value.arrays
        vals = arrays["values21"]
        obs = arrays["observed21"]
        if np.any(obs & ~np.isfinite(vals)) or np.any(~obs & ~np.isnan(vals)):
            return False
        field_index = {field_name: i for i, field_name in enumerate(CANONICAL21)}
        for i, name in enumerate(CANONICAL21):
            selected = vals[:, i][obs[:, i]]
            if name in ("plt", "wbc"):
                if np.any(selected < 0.0):
                    return False
            elif name in ("alt_got", "ast_got"):
                if selected.size:
                    return False
            elif np.any(selected <= 0.0):
                return False
        if np.any(vals[:, field_index["wbc"]][obs[:, field_index["wbc"]]] >= 400.0):
            return False

        age = arrays["age_years"]
        female = arrays["female"]
        probe = arrays["probe_xl"]
        for array in (age, female, probe):
            if np.any(~np.isfinite(array) & ~np.isnan(array)):
                return False
        if np.any(np.isfinite(age) & ((age < 0.0) | (age > 80.0) | (age != np.floor(age)))):
            return False
        if np.any(np.isfinite(female) & ~np.isin(female, (0.0, 1.0))):
            return False
        if np.any(np.isfinite(probe) & ~np.isin(probe, (0.0, 1.0))):
            return False
        for name in ("bmi", "cap", "stiffness", "hba1c", "creatinine"):
            array = arrays[name]
            if np.any(np.isfinite(array) & (array <= 0.0)) or np.any(~np.isfinite(array) & ~np.isnan(array)):
                return False
        for name in ("weight",):
            array = arrays[name]
            if np.any(~np.isfinite(array)) or np.any(array < 0.0):
                return False

        cycle = arrays["cycle"]
        if (
            np.any(~np.isin(cycle, (1, 2)))
            or not np.any(cycle == 1)
            or not np.any(cycle == 2)
            or np.any(np.diff(cycle.astype(np.int16)) < 0)
        ):
            return False
        if np.any(arrays["stratum"] <= 0) or np.any(arrays["psu"] <= 0):
            return False
        for code in (1, 2):
            in_cycle = cycle == code
            for label in np.unique(arrays["stratum"][in_cycle]):
                if np.unique(arrays["psu"][in_cycle & (arrays["stratum"] == label)]).size < 2:
                    return False
        cr_index = field_index["creatinine"]
        if not np.array_equal(arrays["creatinine"], vals[:, cr_index], equal_nan=True):
            return False
        eligible = arrays["eligible"]
        common = (
            np.isfinite(age)
            & (age >= 20.0)
            & (age <= 79.0)
            & np.isfinite(female)
            & np.isfinite(arrays["bmi"])
            & np.isfinite(arrays["cap"])
            & np.isfinite(arrays["stiffness"])
            & np.isfinite(arrays["hba1c"])
            & np.isfinite(arrays["creatinine"])
            & np.isfinite(probe)
            & (arrays["weight"] > 0.0)
            & (obs[:, :9].sum(axis=1) >= 2)
        )
        if np.any(eligible & ~common):
            return False
        renal = arrays["renal_eligible"]
        renal_y = arrays["renal_y"]
        if np.any(renal & (~eligible | (cycle != 2) | ~np.isfinite(renal_y))):
            return False
        if np.any(renal & ~np.isin(renal_y, (0.0, 1.0))):
            return False
        if np.any(~renal & ~np.isnan(renal_y)):
            return False
        if type(value.support) is not _PROXY_TYPE or set(value.support) != {
            "primary", "renal"
        }:
            return False
        if any(type(flag) is not bool for flag in value.support.values()):
            return False
        return dict(value.support) == dict(_support(arrays))
    except Exception:
        return False


def cache_arrays(value: object) -> Mapping[str, np.ndarray]:
    if not validate_private(value):
        _fail()
    return value.arrays


def restore_cache_arrays(value: object) -> PrivateSource:
    try:
        if not isinstance(value, Mapping) or set(value) != set(_ARRAY_DTYPES):
            _fail()
        copied: dict[str, np.ndarray] = {}
        for name, dtype in _ARRAY_DTYPES.items():
            array = value[name]
            if type(array) is not np.ndarray or array.dtype != dtype:
                _fail()
            copied[name] = np.array(array, copy=True, order="C")
        return _private(copied)
    except Exception:
        _fail()


def private_equal(left: object, right: object) -> bool:
    if not validate_private(left) or not validate_private(right):
        return False
    if dict(left.support) != dict(right.support):
        return False
    for name, dtype in _ARRAY_DTYPES.items():
        a, b = left.arrays[name], right.arrays[name]
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if dtype.kind == "f":
            if not np.array_equal(a, b, equal_nan=True):
                return False
        elif not np.array_equal(a, b):
            return False
    return True


__all__ = [
    "SCHEMA",
    "ERROR",
    "CANONICAL21",
    "COLUMNS",
    "PrivateSource",
    "project",
    "validate_private",
    "cache_arrays",
    "restore_cache_arrays",
    "private_equal",
]
