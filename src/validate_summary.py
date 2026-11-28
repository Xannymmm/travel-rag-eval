"""Check that summary.csv metrics are reproducible from per_question.csv."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def _read(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate(per_question: Path, summary: Path) -> list[str]:
    raw_rows, summaries = _read(per_question), _read(summary)
    # Append-only reruns are marked in the existing result_use column. Keep the
    # original row for audit, but use the newest tagged rerun for current metrics.
    selected = {}
    for index, row in enumerate(raw_rows):
        key = (row.get("qid"), row.get("strategy") or row.get("stream"))
        previous = selected.get(key)
        if previous is None or row.get("result_use") == "补跑" or previous[1].get("result_use") != "补跑":
            selected[key] = (index, row)
    rows = [value[1] for value in selected.values()]
    historical_errors = [row for index, row in enumerate(raw_rows)
                         if selected.get((row.get("qid"), row.get("strategy") or row.get("stream")), (None, None))[0] != index
                         and (row.get("status") == "error" or row.get("run_error", "").strip())]
    errors = []
    for item in summaries:
        strategy = item.get("stream") or item.get("strategy")
        if strategy == "M1_Q01-Q04 excluded (20 answerable)":
            heldout = [r for r in rows if r.get("answerable", "").lower() in ("true", "1")
                       and r.get("qid") not in {"M1_Q01", "M1_Q02", "M1_Q03", "M1_Q04"}]
            qids = {r.get("qid") for r in heldout}
            if len(qids) != 20: errors.append(f"heldout subset has {len(qids)} questions, expected 20")
            if int(item.get("n_answerable", -1)) != len(qids): errors.append("heldout n_answerable mismatch")
            if int(item.get("hit_at_k_denominator", -1)) != len(qids): errors.append("heldout Hit@k denominator mismatch")
            for stream in ("A", "B"):
                subset = [r for r in heldout if (r.get("strategy") or r.get("stream")) == stream]
                hits = sum(int(r.get("hit_at_k", "") or 0) for r in subset)
                labels = [int(r["human_correct"]) for r in subset if r.get("human_correct", "") in ("0", "1")]
                if int(item.get(f"hit_at_k_denominator_{stream}", -1)) != len(subset):
                    errors.append(f"heldout {stream} Hit@k denominator mismatch")
                expected_rate = round(hits / len(subset), 4) if subset else ""
                try:
                    actual = float(item[f"hit_at_k_{stream}"])
                    if expected_rate == "" or not math.isclose(actual, expected_rate, abs_tol=0.00005):
                        errors.append(f"heldout {stream} Hit@k mismatch")
                except (KeyError, ValueError): errors.append(f"heldout {stream} Hit@k invalid")
                if int(item.get(f"answer_accuracy_{stream}_denominator", -1)) != len(subset):
                    errors.append(f"heldout {stream} answer-accuracy denominator mismatch")
                if int(item.get(f"answer_accuracy_{stream}_numerator", -1)) != sum(labels):
                    errors.append(f"heldout {stream} answer-accuracy numerator mismatch")
                if len(labels) == len(subset) and subset:
                    try:
                        actual = float(item[f"answer_accuracy_{stream}"])
                        if not math.isclose(actual, round(sum(labels) / len(subset), 4), abs_tol=0.00005):
                            errors.append(f"heldout {stream} answer accuracy mismatch")
                    except (KeyError, ValueError): errors.append(f"heldout {stream} answer accuracy invalid")
            continue
        group = [r for r in rows if (r.get("strategy") or r.get("stream")) == strategy]
        answerable = [r for r in group if r.get("answerable", "").lower() in ("true", "1")]
        no_answer = [r for r in group if r.get("answerable", "").lower() in ("false", "0")]
        error_rows = [r for r in group if r.get("status") == "error" or r.get("run_error", "").strip()]
        no_answer_completed = [r for r in no_answer if r.get("status") != "error" and not r.get("run_error", "").strip()]
        def check_int(key, expected):
            try:
                actual = int(item[key])
            except (KeyError, ValueError):
                errors.append(f"{strategy}: missing/invalid {key}"); return
            if actual != expected: errors.append(f"{strategy}: {key}={actual}, expected {expected}")
        check_int("n_answerable", len(answerable)); check_int("n_unanswerable", len(no_answer))
        check_int("error_count", len(error_rows))
        check_int("unanswerable_error_count", len(no_answer) - len(no_answer_completed))
        try:
            listed_errors = __import__("json").loads(item.get("error_qids", "[]"))
            if len(listed_errors) != len(error_rows): errors.append(f"{strategy}: error_qids does not match per-question errors")
        except ValueError:
            errors.append(f"{strategy}: error_qids is invalid JSON")
        history_for_strategy = [r for r in historical_errors if (r.get("strategy") or r.get("stream")) == strategy]
        check_int("historical_error_count", len(history_for_strategy))
        try:
            history_list = __import__("json").loads(item.get("historical_error_qids", "[]"))
            if len(history_list) != len(history_for_strategy): errors.append(f"{strategy}: historical_error_qids mismatch")
        except ValueError: errors.append(f"{strategy}: historical_error_qids is invalid JSON")
        hits = sum(int(r.get("hit_at_k", "") or 0) for r in answerable)
        check_int("hit_at_k_numerator", hits); check_int("hit_at_k_denominator", len(answerable))
        if answerable:
            expected = round(hits / len(answerable), 4)
            try:
                if not math.isclose(float(item["hit_at_k"]), expected, abs_tol=0.00005): errors.append(f"{strategy}: hit_at_k mismatch")
            except (KeyError, ValueError): errors.append(f"{strategy}: invalid hit_at_k")
        refused = sum(r.get("status") == "insufficient_evidence" for r in no_answer_completed)
        check_int("refusal_correct_numerator", refused); check_int("refusal_correct_denominator", len(no_answer_completed))
        if no_answer_completed:
            try:
                if not math.isclose(float(item["refusal_rate"]), round(refused / len(no_answer_completed), 4), abs_tol=0.00005): errors.append(f"{strategy}: refusal_rate mismatch")
            except (KeyError, ValueError): errors.append(f"{strategy}: invalid refusal_rate")
        checked = [r for r in group if r.get("citations_valid_for_retrieval", "").lower() in ("true", "false", "0", "1")]
        valid = sum(r.get("citations_valid_for_retrieval", "").lower() in ("true", "1") for r in checked)
        check_int("citation_valid_numerator", valid); check_int("citation_valid_denominator", len(checked))
        if checked:
            try:
                if not math.isclose(float(item["citation_valid_rate"]), round(valid / len(checked), 4), abs_tol=0.00005): errors.append(f"{strategy}: citation_valid_rate mismatch")
            except (KeyError, ValueError): errors.append(f"{strategy}: invalid citation_valid_rate")
        labels = [int(r["human_correct"]) for r in answerable if r.get("human_correct", "") in ("0", "1")]
        check_int("answer_accuracy_denominator", len(answerable)); check_int("manual_correctness_labels", len(labels))
        if labels:
            check_int("answer_accuracy_numerator", sum(labels))
        elif item.get("answer_accuracy_numerator", "") not in ("", None):
            errors.append(f"{strategy}: answer_accuracy_numerator should be blank without human labels")
        if len(labels) == len(answerable) and answerable:
            expected = round(sum(labels) / len(answerable), 4)
            try:
                if not math.isclose(float(item["answer_accuracy"]), expected, abs_tol=0.00005): errors.append(f"{strategy}: answer_accuracy mismatch")
            except (KeyError, ValueError): errors.append(f"{strategy}: invalid answer_accuracy")
        elif item.get("answer_accuracy") != "PENDING_MANUAL_LABELS":
            errors.append(f"{strategy}: answer_accuracy should be PENDING_MANUAL_LABELS")
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-question", default="results/per_question.csv")
    p.add_argument("--summary", default="results/summary.csv")
    a = p.parse_args()
    errors = validate(Path(a.per_question), Path(a.summary))
    if errors:
        print("FAIL"); print("\n".join(errors)); return 1
    print("PASS: summary metrics recompute from per_question.csv")
    return 0


if __name__ == "__main__": raise SystemExit(main())
