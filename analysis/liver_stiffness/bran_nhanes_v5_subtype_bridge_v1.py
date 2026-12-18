"""In-memory bridge from NHANES cycles D and E to V5 phenotype data.

The module only prepares records. It does no I/O, fitting, inference,
reporting or serialization. Disease, BMI, retinal and survey values are kept
outside the 21-field ``JointRecord`` clinical representation.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import hmac
import math
from numbers import Real

import numpy as np

from bran_clinical_snapshot_v1 import assign_person_split
from bran_nhanes_joint_labs_v1 import FIELDS, JointRecord, joint_cycle_records
from bran_nhanes_source_reader_v1 import nhanes_numeric_key


_ERROR = "nhanes_subtype_bridge_contract_failed"
_TOKEN_NAMESPACE = b"bran-nhanes-v5-subtype-bridge-v1\x00"


def _readonly(value: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, repr=False)
class SurveyDesign:
    """All positive-MEC-weight demographic rows, separate from CBC anchors."""

    person_tokens: tuple[str, ...]
    weights: np.ndarray
    psu_tokens: tuple[str, ...]
    stratum_tokens: tuple[str, ...]

    def __repr__(self) -> str:
        return "<NHANESV5SurveyDesign private>"

    def __reduce__(self):
        raise TypeError(_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(_ERROR)


@dataclass(frozen=True, repr=False)
class NHANESSubtypeBridge:
    """CBC-anchored adult records and aligned characterization data."""

    cycle: str
    records: tuple[JointRecord, ...]
    person_tokens: tuple[str, ...]
    splits: tuple[str, ...]
    membership: np.ndarray
    membership_known: np.ndarray
    bmi: np.ndarray
    retinal_grade: np.ndarray
    weights: np.ndarray
    psu_tokens: tuple[str, ...]
    stratum_tokens: tuple[str, ...]
    survey_design: SurveyDesign

    def __repr__(self) -> str:
        return "<NHANESV5SubtypeBridge private>"

    def __reduce__(self):
        raise TypeError(_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(_ERROR)


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError(_ERROR)


def _finite(value: object) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer_code(value: object) -> int | None:
    number = _finite(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _token(salt: bytes, cycle: str, kind: str, value: str) -> str:
    message = _TOKEN_NAMESPACE + cycle.encode("ascii") + b"\x00" + kind.encode("ascii") + b"\x00" + value.encode("ascii")
    return hmac.new(salt, message, hashlib.sha256).hexdigest()


def _cycle(cycle: object) -> str:
    _require(isinstance(cycle, str) and cycle in ("D", "E"))
    return cycle


def _materialize(rows: object, *, nullable: bool) -> tuple[Mapping, ...]:
    if rows is None:
        _require(nullable)
        return ()
    _require(not isinstance(rows, (str, bytes)) and isinstance(rows, Iterable))
    result = tuple(rows)
    _require(all(isinstance(row, Mapping) for row in result))
    return result


def _demo_index(cycle: str, rows: tuple[Mapping, ...]) -> dict[str, Mapping]:
    release = 4 if cycle == "D" else 5
    result: dict[str, Mapping] = {}
    for row in rows:
        _require({"SEQN", "SDDSRVYR", "RIDAGEYR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"}.issubset(row))
        key = nhanes_numeric_key(row["SEQN"])
        _require(key not in result)
        _require(nhanes_numeric_key(row["SDDSRVYR"]) == str(release))
        result[key] = row
    return result


def _optional_index(rows: tuple[Mapping, ...], key_name: str, demos: Mapping[str, Mapping]) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for row in rows:
        _require({"SEQN", key_name}.issubset(row))
        key = nhanes_numeric_key(row["SEQN"])
        _require(key in demos and key not in result)
        result[key] = row
    return result


def _survey_fields(row: Mapping, salt: bytes, cycle: str) -> tuple[float, str | None, str | None]:
    # Group membership is source metadata, not a function of analytic weight.
    # Zero-weight CBC anchors also keep their cycle-specific groups.
    psu, stratum = nhanes_numeric_key(row["SDMVPSU"]), nhanes_numeric_key(row["SDMVSTRA"])
    raw_weight = _finite(row["WTMEC2YR"])
    weight = raw_weight / 2.0 if raw_weight is not None and raw_weight > 0.0 else 0.0
    # PSU codes are not unique across strata. The cluster token uses both, so
    # PSUs with the same number in different strata stay separate.
    return weight, _token(salt, cycle, "psu", stratum + ":" + psu), _token(salt, cycle, "stratum", stratum)


def _membership(row: Mapping | None) -> tuple[bool, bool]:
    code = None if row is None else _integer_code(row["DIQ010"])
    return code == 1, code in (1, 2, 3)


def _bmi(row: Mapping | None) -> float:
    value = None if row is None else _finite(row["BMXBMI"])
    return value if value is not None and value > 0.0 else math.nan


def _retinal_grade(row: Mapping | None) -> float:
    code = None if row is None else _integer_code(row["OPDURL4"])
    return float(code) if code in (1, 2, 3, 4) else math.nan


def _frozen_record(record: JointRecord) -> JointRecord:
    return JointRecord(
        record.person,
        _readonly(record.values, np.float64),
        _readonly(record.observed, bool),
        _readonly(record.calibration, np.uint8),
        record.age,
        record.cycle,
    )


def build_cycle(
    cycle,
    demo_rows,
    cbc_rows,
    biopro_rows,
    diq_rows,
    bmx_rows,
    retinal_rows,
    salt,
) -> NHANESSubtypeBridge:
    """Build one CBC-anchored D and E bridge from the caller's rows.

    ``diq_rows``, ``bmx_rows`` and ``retinal_rows`` may be ``None`` or omit a
    participant. Either case gives missing characterization, never a made-up
    clinical record. Any malformed, duplicate or orphan linkage raises one
    generic error.
    """
    try:
        selected_cycle = _cycle(cycle)
        _require(isinstance(salt, bytes) and len(salt) == 32)
        demos = _materialize(demo_rows, nullable=False)
        cbc = _materialize(cbc_rows, nullable=False)
        biopro = _materialize(biopro_rows, nullable=False)
        diq = _materialize(diq_rows, nullable=True)
        bmx = _materialize(bmx_rows, nullable=True)
        retinal = _materialize(retinal_rows, nullable=True)
        demo_by_person = _demo_index(selected_cycle, demos)
        diq_by_person = _optional_index(diq, "DIQ010", demo_by_person)
        bmx_by_person = _optional_index(bmx, "BMXBMI", demo_by_person)
        retinal_by_person = _optional_index(retinal, "OPDURL4", demo_by_person)

        # The existing helper is the only clinical construction path. It applies
        # the two-observed-CBC anchor and the CBC, BIOPRO and demographic linkage
        # rules. Every two-CBC clinical anchor is kept. Age is stored separately,
        # and the packer sets the age-40 lower bound later, so unknown, younger
        # and top-coded typed-age records are not dropped here.
        clinical_source = tuple(joint_cycle_records(selected_cycle, demos, cbc, biopro))

        person_tokens: list[str] = []
        splits: list[str] = []
        membership: list[bool] = []
        membership_known: list[bool] = []
        bmi: list[float] = []
        retinal_grade: list[float] = []
        weights: list[float] = []
        psu_tokens: list[str] = []
        stratum_tokens: list[str] = []
        records: list[JointRecord] = []
        for record in clinical_source:
            native_person = record.person
            demo = demo_by_person[native_person]
            weight, psu, stratum = _survey_fields(demo, salt, selected_cycle)
            person_token = _token(salt, selected_cycle, "person", native_person)
            person_tokens.append(person_token)
            records.append(_frozen_record(record))
            # Keep the existing source and person split rule unchanged.
            splits.append(assign_person_split("nhanes", native_person, salt=salt))
            is_member, known = _membership(diq_by_person.get(native_person))
            membership.append(is_member)
            membership_known.append(known)
            bmi.append(_bmi(bmx_by_person.get(native_person)))
            retinal_grade.append(_retinal_grade(retinal_by_person.get(native_person)))
            weights.append(weight)
            psu_tokens.append(psu)
            stratum_tokens.append(stratum)

        design_people: list[str] = []
        design_weights: list[float] = []
        design_psu: list[str] = []
        design_stratum: list[str] = []
        for native_person, demo in demo_by_person.items():
            weight, psu, stratum = _survey_fields(demo, salt, selected_cycle)
            if weight == 0.0:
                continue
            _require(psu is not None and stratum is not None)
            design_people.append(_token(salt, selected_cycle, "person", native_person))
            design_weights.append(weight)
            design_psu.append(psu)
            design_stratum.append(stratum)

        return NHANESSubtypeBridge(
            cycle=selected_cycle,
            records=tuple(records),
            person_tokens=tuple(person_tokens),
            splits=tuple(splits),
            membership=_readonly(np.asarray(membership), bool),
            membership_known=_readonly(np.asarray(membership_known), bool),
            bmi=_readonly(np.asarray(bmi), np.float64),
            retinal_grade=_readonly(np.asarray(retinal_grade), np.float64),
            weights=_readonly(np.asarray(weights), np.float64),
            psu_tokens=tuple(psu_tokens),
            stratum_tokens=tuple(stratum_tokens),
            survey_design=SurveyDesign(
                person_tokens=tuple(design_people),
                weights=_readonly(np.asarray(design_weights), np.float64),
                psu_tokens=tuple(design_psu),
                stratum_tokens=tuple(design_stratum),
            ),
        )
    except Exception:
        raise ValueError(_ERROR) from None


def _age_arrays(record: JointRecord) -> tuple[float, float, float, int, bool]:
    """Encode the existing typed-age representation without scalarizing caps."""
    age = record.age
    kind = getattr(age, "kind", None)
    lower = _finite(getattr(age, "lower_years", None))
    value = _finite(getattr(age, "reported_years", None))
    if kind == "reported_year" and value is not None:
        return value, math.nan, math.nan, 0, bool(lower is not None and lower >= 40.0)
    if kind == "topcoded" and lower is not None:
        return math.nan, lower, math.nan, 2, bool(lower >= 40.0)
    return math.nan, math.nan, math.nan, 3, False


def _unicode(values: Iterable[str], width: int) -> np.ndarray:
    return _readonly(np.asarray(tuple(values), dtype=f"<U{width}"), np.dtype(f"<U{width}"))


def pack_private_cycles(cycles: object) -> dict[str, np.ndarray]:
    """Pack the bridge into plain numeric arrays for the admission runner.

    Native SEQNs exist only in the temporary bridge objects used for the
    duplicate check. The returned arrays hold salted tokens instead. Full
    positive-weight DEMO design rows stay separate from clinical anchors.
    """
    try:
        _require(not isinstance(cycles, (str, bytes)) and isinstance(cycles, Iterable))
        bridges = tuple(cycles)
        _require(bridges and all(type(item) is NHANESSubtypeBridge for item in bridges))
        _require({item.cycle for item in bridges} == {"D", "E"} and len(bridges) == 2)
        seen_native: set[str] = set()
        record_count = 0
        design_offset = 0
        values: list[np.ndarray] = []
        observed: list[np.ndarray] = []
        calibration: list[np.ndarray] = []
        age_value: list[float] = []
        age_lower: list[float] = []
        age_upper: list[float] = []
        age_kind: list[int] = []
        age_eligible: list[bool] = []
        weights: list[float] = []
        diabetes: list[bool] = []
        diabetes_known: list[bool] = []
        retinal_grade: list[float] = []
        bmi: list[float] = []
        split: list[int] = []
        person_tokens: list[str] = []
        cycle: list[int] = []
        design_indices: list[int] = []
        design_weights: list[float] = []
        design_psu: list[str] = []
        design_stratum: list[str] = []
        design_cycle: list[int] = []

        for bridge in bridges:
            n = len(bridge.records)
            _require(
                len(bridge.person_tokens) == len(bridge.splits) == len(bridge.psu_tokens) == len(bridge.stratum_tokens) == n
                and all(array.shape == (n,) for array in (bridge.membership, bridge.membership_known, bridge.bmi,
                                                           bridge.retinal_grade, bridge.weights))
            )
            _require(bridge.survey_design.weights.shape == (len(bridge.survey_design.person_tokens),))
            _require(len(bridge.survey_design.person_tokens) == len(bridge.survey_design.psu_tokens) == len(bridge.survey_design.stratum_tokens))
            local_design = {token: design_offset + index for index, token in enumerate(bridge.survey_design.person_tokens)}
            _require(len(local_design) == len(bridge.survey_design.person_tokens))
            cycle_code = 0 if bridge.cycle == "D" else 1
            for token, weight, psu, stratum in zip(bridge.survey_design.person_tokens, bridge.survey_design.weights,
                                                   bridge.survey_design.psu_tokens, bridge.survey_design.stratum_tokens, strict=True):
                _require(isinstance(token, str) and len(token) == 64 and float(weight) > 0.0 and math.isfinite(float(weight)))
                _require(isinstance(psu, str) and len(psu) == 64 and isinstance(stratum, str) and len(stratum) == 64)
            for record, token, row_split, psu, stratum, weight, diabetic, known, row_bmi, grade in zip(
                bridge.records, bridge.person_tokens, bridge.splits, bridge.psu_tokens, bridge.stratum_tokens,
                bridge.weights, bridge.membership, bridge.membership_known, bridge.bmi, bridge.retinal_grade, strict=True,
            ):
                _require(type(record) is JointRecord and record.cycle == bridge.cycle and record.person not in seen_native)
                seen_native.add(record.person)
                _require(isinstance(token, str) and len(token) == 64 and row_split in ("train", "validation", "test"))
                _require(isinstance(psu, str) and len(psu) == 64 and isinstance(stratum, str) and len(stratum) == 64)
                _require(record.values.shape == record.observed.shape == record.calibration.shape == (len(FIELDS),))
                _require(np.isfinite(record.values[record.observed]).all())
                value, lower, upper, kind, eligible = _age_arrays(record)
                values.append(record.values)
                observed.append(record.observed)
                calibration.append(record.calibration)
                age_value.append(value); age_lower.append(lower); age_upper.append(upper); age_kind.append(kind); age_eligible.append(eligible)
                numeric_weight, numeric_grade, numeric_bmi = float(weight), float(grade), float(row_bmi)
                _require(math.isfinite(numeric_weight) and numeric_weight >= 0.0)
                _require(math.isnan(numeric_grade) or numeric_grade in (1.0, 2.0, 3.0, 4.0))
                _require(math.isnan(numeric_bmi) or (math.isfinite(numeric_bmi) and numeric_bmi > 0.0))
                weights.append(numeric_weight); diabetes.append(bool(diabetic)); diabetes_known.append(bool(known))
                retinal_grade.append(numeric_grade); bmi.append(numeric_bmi)
                split.append({"train": 0, "validation": 1, "test": 2}[row_split])
                person_tokens.append(token); cycle.append(cycle_code)
                design_indices.append(local_design.get(token, -1))
                _require((float(weight) > 0.0) == (design_indices[-1] >= 0))
                record_count += 1
            design_weights.extend(float(value) for value in bridge.survey_design.weights)
            design_psu.extend(bridge.survey_design.psu_tokens)
            design_stratum.extend(bridge.survey_design.stratum_tokens)
            design_cycle.extend([cycle_code] * len(bridge.survey_design.person_tokens))
            design_offset += len(bridge.survey_design.person_tokens)

        width = len(FIELDS)
        packed = {
            "values": _readonly(np.stack(values) if values else np.empty((0, width)), np.float64),
            "observed": _readonly(np.stack(observed) if observed else np.empty((0, width), bool), bool),
            "calibration_code": _readonly(np.stack(calibration) if calibration else np.empty((0, width), np.uint8), np.uint8),
            "age_value": _readonly(np.asarray(age_value), np.float64),
            "age_lower": _readonly(np.asarray(age_lower), np.float64),
            "age_upper": _readonly(np.asarray(age_upper), np.float64),
            "age_kind": _readonly(np.asarray(age_kind), np.int64),
            "age_eligible": _readonly(np.asarray(age_eligible), bool),
            "weights": _readonly(np.asarray(weights), np.float64),
            "diabetes": _readonly(np.asarray(diabetes), bool),
            "membership_known": _readonly(np.asarray(diabetes_known), bool),
            "retinal_grade": _readonly(np.asarray(retinal_grade), np.float64),
            "bmi": _readonly(np.asarray(bmi), np.float64),
            "split": _readonly(np.asarray(split), np.int8),
            "person_token": _unicode(person_tokens, 64),
            "cycle": _readonly(np.asarray(cycle), np.int8),
            "design_index": _readonly(np.asarray(design_indices), np.int64),
            "design_weights": _readonly(np.asarray(design_weights), np.float64),
            "design_psu": _unicode(design_psu, 64),
            "design_stratum": _unicode(design_stratum, 64),
            "design_cycle": _readonly(np.asarray(design_cycle), np.int8),
        }
        _require(all(type(value) is np.ndarray and value.dtype.kind != "O" and not value.flags.writeable for value in packed.values()))
        _require(packed["values"].shape == (record_count, width) and packed["design_weights"].shape == (design_offset,))
        return packed
    except Exception:
        raise ValueError(_ERROR) from None
