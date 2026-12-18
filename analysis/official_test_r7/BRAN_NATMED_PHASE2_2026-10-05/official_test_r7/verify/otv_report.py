"""report.md for the official-test exclusion verifier.

validate_prose rejects semicolons, em dashes and colons inside sentences on
every generated line that is not a table row, a heading or a code span.
"""
from __future__ import annotations

import re

FORBIDDEN = (";", "—", "–")


def validate_prose(text: str) -> None:
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("|", "#", "```")):
            continue
        body = re.sub(r"`[^`]*`", "", stripped)
        for mark in FORBIDDEN:
            if mark in body:
                raise ValueError(f"report_punctuation_line_{number}")
        if re.search(r"[A-Za-z0-9)] *: ", body) or body.endswith(":"):
            raise ValueError(f"report_colon_line_{number}")


def _yes(value) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "not established" if value is None else str(value)


def _list(values) -> str:
    values = [str(v) for v in (values or [])]
    if not values:
        return "none"
    return ", ".join(f"`{v}`" for v in values)


def render(aggregate: dict) -> str:
    v = aggregate["verdict"]
    p = aggregate.get("predecessor", {})
    fields = p.get("fields", {})
    loader = p.get("loader", {})
    access = p.get("access_log", {})
    static = aggregate.get("bran_lineage", {})
    info = static.get("closure", {})
    hits = static.get("hits", {})
    manifests = aggregate.get("manifests", {})
    identity = aggregate.get("identity_check", {})
    tower = aggregate.get("retinal_tower", {})
    lines = [
        "# Official test exclusion verification",
        "",
        f"Mode `{aggregate['mode']}`. Protocol SHA-256 `{aggregate['protocol_sha256']}`.",
        "",
        "## Verdict",
        "",
        "| Question | Answer |",
        "| --- | --- |",
        f"| No static path, receipt flag or recorded code in the BRAN closure decodes or scores the official test "
        f"condition labels or blood counts | "
        f"{v['bran_lineage_never_decoded_or_scored_official_test_labels_or_blood_counts']} |",
        f"| R7 development identities equal the train and validation rows, and no BRAN fold, fit or selection path "
        f"reaches the official test | {v['official_test_excluded_from_every_bran_fold_fit_and_selection']} |",
        f"| Predecessor read record | {v['predecessor_read_record']} |",
        f"| Never decoded by any run, the strict wording of master outline step 15 | "
        f"{_yes(v['strict_never_decoded_by_any_run'])} |",
        f"| Condition labels or blood counts scored as targets by any run | "
        f"{_yes(v['condition_labels_or_blood_counts_scored_as_targets_by_any_run'])} |",
        f"| Overall | `{v['overall']}` |",
        f"| Scoring eligibility | `{v['scoring_eligibility']}` |",
        f"| Named exceptions the author must acknowledge | {_list([e.get('id') for e in v.get('named_exceptions', [])])} |",
        "",
    ]
    if v["overall"] == "fail_closed":
        lines += ["The verifier failed closed. Each reason below names a fact it could not establish. "
                  "No official test scoring may proceed until every reason is resolved and the verifier is rerun "
                  "in a new attempt folder.", ""]
        for reason in v["fail_closed_reasons"]:
            lines.append(f"- `{reason}`")
        lines.append("")
    else:
        lines += [
            "The verifier established three facts for BRAN. The R7 development identities equal the train and "
            "validation rows of participants.tsv, checked against the R7 selection digest. No static path in the "
            "BRAN code closure reaches the official test split. No sealed BRAN receipt records official test access, "
            "and the code recorded by every required receipt is the code analysed here. Other BRAN runs were not "
            "given an identity check of their own, so for them the evidence is the static analysis and their "
            "receipts. The predecessor run of 26 August 2026 did decode some official test inputs, as recorded "
            "below, so the strict wording of master outline step 15 is not met. A BRAN scoring of the official "
            "test can only be presented as a previously accessed paired check, and only after the author "
            "acknowledges this record and each named exception.",
            "",
        ]
        for item in v.get("named_exceptions", []):
            fact = str(item.get("fact", ""))
            lines += [f"Named exception `{item.get('id')}`. {fact[:1].upper() + fact[1:]}.", ""]
    lines += [
        "## What the predecessor run read for the official test people",
        "",
        "These facts come from the code that produced the official test result. The verifier hashed that code "
        "and compared each digest with the code digests recorded inside the result file.",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Code identical to the scored run | {_yes(all(r.get('equal') for r in p.get('code_identity', {}).values()) if p.get('code_identity') else None)} |",
        f"| Splits loaded by the input loader | {_list(loader.get('splits_loaded'))} |",
        f"| Participant columns read | {_list(loader.get('participants_columns'))} |",
        f"| Assembly steps run for every split | {_list(loader.get('assembly_calls'))} |",
        f"| Continuous fields read as encoder inputs | {fields.get('continuous_fields_read_for_every_split', 'not established')} |",
        f"| Blood count fields read as encoder inputs | {_list(fields.get('blood_count_fields_read_as_inputs'))} |",
        f"| Condition source codes read as encoder inputs | {_list(fields.get('condition_source_codes_read'))} |",
        f"| Study group mapped to a diabetes input | {_yes(fields.get('study_group_mapped_to_diabetes_input'))} |",
        f"| Binary fields eligible as predecessor inputs | {_list(fields.get('binary_fields_eligible_as_predecessor_inputs'))} |",
        f"| R7 endpoints whose source field was decoded as an input | {_list(fields.get('r7_endpoints_whose_source_field_was_decoded_as_input'))} |",
        f"| R7 endpoints never decoded for these people | {_list(fields.get('r7_endpoints_not_decoded'))} |",
        f"| Targets scored | {_list(access.get('scored_target_names'))} |",
        f"| Scored targets equal the functional target manifest | {_yes((p.get('scored_targets') or {}).get('scored_targets_are_the_manifest_functional_targets'))} |",
        f"| Readout selection used the test | {_yes((access.get('booleans') or {}).get('readout_selection_used_test'))} |",
        f"| Representation refit for the test | {_yes((access.get('booleans') or {}).get('representation_refit_for_test'))} |",
        f"| Per-patient predictions emitted | {_yes((access.get('booleans') or {}).get('per_patient_predictions_emitted'))} |",
        f"| Official test people in the result, floored to 20 | {(access.get('counts_floor20') or {}).get('test_patient_count', 'not established')} |",
        "",
        "Decoded here means that a person's value was selected into an analysis array, passed to a model or "
        "used as a target. Parsing a whole source table and keeping only selected identities before any array "
        "is assembled would not count as decoding. The verifier does not check how each loader filters "
        "identities. Its evidence for BRAN is the static split analysis, the receipts and the identity check "
        "below.",
        "",
        "## BRAN code closure",
        "",
        f"The closure started from {info.get('entry_files', 0)} entry files and the lane folders and reached "
        f"{info.get('modules_in_closure', 0)} modules, of which {info.get('parsed_modules', 0)} were parsed. "
        f"Its digest is `{info.get('closure_digest_sha256', '')}`.",
        "",
        "| Check | Hits |",
        "| --- | --- |",
    ]
    for key in ("test_capable_symbol_use", "split_parameter_test_call", "test_capable_split_reader",
                "unguarded_split_reader", "unverifiable_module", "unadjudicated_participants_reader"):
        lines.append(f"| {key.replace('_', ' ')} | {len(hits.get(key, []))} |")
    lines.append("")
    for key, items in hits.items():
        for item in items[:30]:
            where = item.get("module")
            detail = ", ".join(f"{k} {item[k]}" for k in sorted(item) if k != "module")
            lines.append(f"- {key.replace('_', ' ')} in `{where}` with {detail}")
    readers = info.get("split_aware_participant_readers", {})
    lines += [
        "",
        f"Split-aware AI-READI participant readers in the closure were classified as guarded for "
        f"{len(readers.get('guarded_train_val', []))} modules, test capable for "
        f"{len(readers.get('test_capable', []))} modules and unguarded for "
        f"{len(readers.get('unguarded', []))} modules. Predecessor modules in the closure are "
        f"{_list(info.get('predecessor_modules_in_closure'))}. Their test paths are reachable only through the "
        f"symbols checked above.",
        "",
        "Some modules in the closure can select the official test split, but BRAN code imports from them only names "
        "that never reach split selection. A call that fixes the split set to train and validation does not count as "
        "reaching it.",
        "",
        "| Test-capable module | Names BRAN code imports | Names that reach split selection |",
        "| --- | --- | --- |",
    ]
    for row in info.get("test_capable_modules_imported_only_for_split_free_names", []):
        lines.append(f"| `{row['module']}` | {_list(row['names_imported_by_bran_code'])} | "
                     f"{_list(row['names_reaching_split_selection'])} |")
    lines += [
        "",
        "Modules that read participants.tsv without naming the split column cannot be classified by the split "
        "rules. Each one in the closure must be in the adjudicated registry with the same SHA-256 that was read. "
        "Any other such module fails closed.",
        "",
        "| Adjudicated module | Reason it cannot reach the official test |",
        "| --- | --- |",
    ]
    for row in info.get("adjudicated_no_split_readers_in_closure", []):
        lines.append(f"| `{row['module']}` | {row['reason']} |")
    lines += [
        "",
        "## Sealed receipts",
        "",
        f"The verifier read {manifests.get('files_scanned', 0)} of {manifests.get('files_considered', 0)} receipt "
        f"files in sealed BRAN run folders. It found {len(manifests.get('violations', []))} keys that record "
        f"official test access with the value true. {len(manifests.get('unverifiable', []))} files could not be read, "
        "and any such file makes the verdict fail closed.",
        "",
        "Every code digest recorded inside each required receipt was compared with the current file, so the code "
        "analysed above is the code those runs recorded.",
        "",
        "| Required receipt | Code digests compared | Problems |",
        "| --- | --- | --- |",
    ]
    for name, row in sorted((manifests.get("required_code_identity") or {}).items()):
        lines.append(f"| `{name}` | {row.get('entries_compared', 0)} | {row.get('problem_count', 0)} |")
    lines += [
        "",
        "| Required receipt | Readable |",
        "| --- | --- |",
    ]
    for name, ok in sorted((manifests.get("required") or {}).items()):
        lines.append(f"| `{name}` | {_yes(ok)} |")
    lines += [
        "",
        "## Identity check",
        "",
        f"Status `{identity.get('status', 'not run')}`. This step reads two columns of the participants table, "
        "person identifier and recommended split, and releases only the checks below.",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for key in ("participants_bytes_match_canonical_pin", "participants_bytes_match_source_policy",
                "selection_protocol_matches_paired_source_pin", "person_ids_unique",
                "development_people_equal_expected", "development_identity_digest_equals_r7_selection",
                "official_test_overlaps_development", "official_test_people_floor20",
                "rows_outside_train_val_test_floor20", "dataset_root_matches_named_fm_protocol"):
        if key in identity:
            lines.append(f"| {key.replace('_', ' ')} | {_yes(identity[key])} |")
    lines += [
        "",
        "## Retinal tower",
        "",
        f"The adapted retinal tower was trained on {_list(tower.get('adaptation_sources'))}. Its contract records "
        f"{tower.get('ai_readi_source_tag_count', 'an unknown number of')} AI-READI source tags and "
        f"{tower.get('paired_ai_readi_images_used_for_adaptation', 'an unknown number of')} paired AI-READI images. "
        "The contract supports exclusion by source tag only, because the historical cache kept no per-file "
        "identities, and the verifier records this as a named exception. The tower embedded every AI-READI "
        "photograph at inference only, official test photographs included. The predecessor used those "
        "embeddings as inputs, and the R7 retinal inputs for official test people come from the same embeddings.",
        "",
        "## Privacy",
        "",
        "No patient row, identifier, label, prediction, embedding or bootstrap draw was written. Counts are floored "
        "to 20. Code locations are file names and line numbers only.",
        "",
    ]
    text = "\n".join(lines)
    validate_prose(text)
    return text
