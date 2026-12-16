"""Local train/test overlap triage; candidate signals, not a leakage verdict."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import re
import sys
import unicodedata

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
DECIMAL = re.compile(r"(?:0?\.[0-9]{1,6}|1(?:\.0{1,6})?)\Z")
GRAM = 3
MAX_TEXT = 8192
MAX_LINE = 64 * 1024
MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 1000
MAX_PAIRS = 25_000
SCOPE_NOTE = "Exact, near and same-source signals require review; they do not confirm leakage or semantic equivalence."
SCORE_NOTE = "Cohort shift on fixed outcomes, not causal evidence or a retraining result."


class ScopeError(Exception):
    pass


@dataclass(frozen=True)
class Row:
    id: str
    raw: str
    source: str | None
    normalized: str
    grams: frozenset[str]


def fail(where, why):
    raise ScopeError(f"{where}: {why}")


def object_no_duplicates(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def reject_constant(_):
    raise ValueError("unsupported JSON constant")


def records(path, label):
    try:
        with path.open("rb") as f:
            consumed = emitted = 0
            for line in count(1):
                raw = f.readline(MAX_LINE + 1)
                if not raw:
                    return
                where = f"{label} line {line}"
                consumed += len(raw)
                if len(raw) > MAX_LINE or consumed > MAX_BYTES:
                    fail(where, "JSONL exceeds input limits")
                if not raw.strip():
                    continue
                emitted += 1
                if emitted > MAX_ROWS:
                    fail(where, f"more than {MAX_ROWS} records")
                try:
                    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=object_no_duplicates,
                                     parse_constant=reject_constant)
                except (ValueError, RecursionError) as exc:
                    suffix = " (duplicate JSON key)" if str(exc) == "duplicate JSON key" else ""
                    fail(where, "invalid JSON or UTF-8" + suffix)
                if not isinstance(obj, dict):
                    fail(where, "expected a JSON object")
                yield where, obj
    except OSError:
        fail(label, "cannot read the JSONL file")


def token(obj, key, where, pattern=ID):
    value = obj.get(key)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        fail(where, f"invalid {key}: expected a nonempty printable identifier")
    return value


def schema(obj, required, optional, where):
    if not required <= obj.keys() or obj.keys() - required - optional:
        fail(where, "missing fields or unsupported fields")


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def grams(s):
    return frozenset(s[i:i + GRAM] for i in range(len(s) - GRAM + 1))


def split_rows(path, label):
    seen = {}
    for where, obj in records(path, label):
        schema(obj, {"id", "text"}, {"source_id"}, where)
        ident = token(obj, "id", where)
        if ident in seen:
            fail(where, "duplicate id in this split")
        raw = obj["text"]
        if not isinstance(raw, str) or len(raw) > MAX_TEXT:
            fail(where, f"text must be a string up to {MAX_TEXT} characters")
        try:
            raw.encode("utf-8")
        except UnicodeEncodeError:
            fail(where, "text must be valid Unicode")
        source = token(obj, "source_id", where) if "source_id" in obj else None
        normalized = normalize(raw)
        if len(normalized) > 3 * MAX_TEXT:
            fail(where, "normalized text exceeds input limits")
        seen[ident] = Row(ident, raw, source, normalized, grams(normalized))
    if not seen:
        fail(label, "no records")
    return sorted(seen.values(), key=lambda x: x.id)


def split_fingerprint(rows):
    digest = sha256(b"splitscope/split-v1\n")
    for row in rows:
        identity = json.dumps([row.id, row.raw, row.source], ensure_ascii=False, separators=(",", ":"))
        digest.update(identity.encode("utf-8") + b"\n")
    return digest.hexdigest()


def fingerprint_guard(train_sha, test_sha, args):
    if (args.review is not None or args.outcomes is not None) and not (
        args.expect_train_sha256 and args.expect_test_sha256
    ):
        fail("review/outcomes", "sidecar analysis requires both --expect-train-sha256 and --expect-test-sha256")
    for label, actual, expected in [
        ("train", train_sha, args.expect_train_sha256), ("test", test_sha, args.expect_test_sha256),
    ]:
        if expected is not None and (not HEX.fullmatch(expected) or actual != expected):
            fail(label, "split fingerprint mismatch (expected lowercase SHA-256 of the selected split)")


def threshold_value(raw):
    if not DECIMAL.fullmatch(raw):
        raise argparse.ArgumentTypeError("threshold must be a decimal in (0, 1] with at most 6 decimal places")
    number = Decimal(raw)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("threshold must be in (0, 1]")
    return number


def candidate_pairs(train, test, threshold):
    if len(train) * len(test) > MAX_PAIRS:
        fail("inputs", f"pair limit exceeded ({MAX_PAIRS:,} train→test comparisons)")
    positive, source = [], []
    cutoff_num, cutoff_den = threshold.as_integer_ratio()
    for left in train:
        for right in test:
            ids = {"train_id": left.id, "test_id": right.id}
            if left.source is not None and left.source == right.source:
                source.append(ids)
            if not left.normalized or not right.normalized:
                continue
            exact = left.normalized == right.normalized
            shared = len(left.grams & right.grams)
            union = len(left.grams) + len(right.grams) - shared
            near = bool(left.grams and right.grams) and shared * cutoff_den >= union * cutoff_num
            if exact or near:
                positive.append({**ids, "kind": "normalized_exact" if exact else "near",
                                 "jaccard": round(shared / union, 6) if union else None,
                                 "shared_trigrams": shared, "union_trigrams": union})
    return positive, source


def read_reviews(path, candidates):
    if path is None:
        return []
    by_id = {}
    for where, obj in records(path, "review"):
        schema(obj, {"test_id", "decision"}, {"reason_code"}, where)
        test_id = token(obj, "test_id", where)
        if test_id in by_id:
            fail(where, "duplicate test_id in review")
        if test_id not in candidates:
            fail(where, "test_id has no review signal in this scan")
        decision = obj.get("decision")
        if decision not in ("keep", "exclude"):
            fail(where, "decision must be keep or exclude")
        data = {"test_id": test_id, "decision": decision}
        if "reason_code" in obj:
            data["reason_code"] = token(obj, "reason_code", where)
        by_id[test_id] = data
    return [by_id[k] for k in sorted(by_id)]


def read_outcomes(path, test_ids):
    if path is None:
        return None, None
    seen = {}
    fields = ("task", "model", "model_version")
    identity = None
    for where, obj in records(path, "outcomes"):
        schema(obj, {"test_id", "correct", *fields}, set(), where)
        test_id = token(obj, "test_id", where)
        if test_id in seen:
            fail(where, "duplicate test_id in outcomes")
        if type(obj["correct"]) is not bool:
            fail(where, "correct must be boolean")
        metadata = {k: token(obj, k, where, TAG) for k in fields}
        if identity is None:
            identity = metadata
        elif metadata != identity:
            fail(where, "outcomes must have the same task/model/model_version")
        seen[test_id] = obj["correct"]
    if seen.keys() != test_ids:
        fail("outcomes", "outcome records must exactly match all test ids in the original split")
    return seen, identity


def metric(ids, outcomes):
    n = len(ids)
    correct = None if outcomes is None else sum(outcomes[k] for k in ids)
    return {"n": n, "correct": correct, "accuracy": round(correct / n, 6)
            if n and correct is not None else None}


def make_report(args):
    train = split_rows(args.train, "train")
    test = split_rows(args.test, "test")
    train_sha, test_sha = split_fingerprint(train), split_fingerprint(test)
    fingerprint_guard(train_sha, test_sha, args)
    content, source = candidate_pairs(train, test, args.threshold)
    candidate_ids = {r["test_id"] for r in [*content, *source]}
    test_ids = {r.id for r in test}
    reviewed = read_reviews(args.review, candidate_ids)
    excluded = {r["test_id"] for r in reviewed if r["decision"] == "exclude"}
    pending = candidate_ids - {r["test_id"] for r in reviewed}
    outcomes, identity = read_outcomes(args.outcomes, test_ids)
    all_m, kept_m = metric(test_ids, outcomes), metric(test_ids - excluded, outcomes)
    shift = None
    if outcomes is not None and kept_m["n"]:
        shift = round(100 * (kept_m["correct"] / kept_m["n"] - all_m["correct"] / all_m["n"]), 6)
    return {
        "format": "splitscope/1",
        "interpretation": SCOPE_NOTE,
        "algorithm": {
            "direction": "train_to_test",
            "normalization": "Unicode NFKC, Unicode casefold, collapse whitespace to one ASCII space",
            "near": "Jaccard of unique Unicode character trigrams including spaces; threshold inclusive",
            "ngram_size": GRAM,
            "threshold": format(args.threshold, "f"),
            "short_text": "Empty normalized text has no content match. Short nonempty text supports exact only.",
            "unicode_version": unicodedata.unidata_version,
        },
        "inputs": {
            "train_rows": len(train), "test_rows": len(test),
            "train_empty_normalized": sum(not r.normalized for r in train),
            "test_empty_normalized": sum(not r.normalized for r in test),
            "train_sha256": train_sha, "test_sha256": test_sha,
            "fingerprints_pinned": bool(args.expect_train_sha256 and args.expect_test_sha256),
        },
        "content_candidates": content,
        "same_source_pairs": source,
        "review": {
            "decisions": reviewed,
            "pending_test_ids": sorted(pending),
            "excluded_test_ids": sorted(excluded),
            "binding": "Sidecars match by test ID only after both supplied split fingerprints match; this does not authenticate the sidecars.",
        },
        "cohorts": {
            "frozen_run": identity,
            "all": all_m, "retained": kept_m,
            "accuracy_shift_percentage_points": shift,
            "interpretation": SCORE_NOTE,
        },
    }


def show(report):
    print("SplitScope — local train→test review")
    print(report["interpretation"])
    inputs = report["inputs"]
    print(f"Train: {inputs['train_rows']} rows | Test: {inputs['test_rows']} rows | "
          f"Empty normalized text: {inputs['train_empty_normalized']} train / {inputs['test_empty_normalized']} test")
    print(f"Train fingerprint: {inputs['train_sha256']}\nTest fingerprint:  {inputs['test_sha256']}")
    if inputs["fingerprints_pinned"]:
        print("Both split fingerprints match the supplied pins.")
    algorithm = report["algorithm"]
    print(f"\nContent candidates (exact, or trigram Jaccard ≥ {algorithm['threshold']}):")
    for row in report["content_candidates"]:
        score = "n/a" if row["jaccard"] is None else f"{row['jaccard']:.3f}"
        print(f"  {row['train_id']} → {row['test_id']}: {row['kind']} ({score})")
    if not report["content_candidates"]:
        print("  (none)")
    print("\nSeparate same-source signals:")
    for row in report["same_source_pairs"]:
        print(f"  {row['train_id']} → {row['test_id']}")
    if not report["same_source_pairs"]:
        print("  (none)")
    review = report["review"]
    print("\nExplicit review (no automatic exclusion):")
    for item in review["decisions"]:
        reason = f" ({item['reason_code']})" if "reason_code" in item else ""
        print(f"  {item['test_id']}: {item['decision']}{reason}")
    print(f"  Pending: {', '.join(review['pending_test_ids']) or '(none)'}")
    cohorts = report["cohorts"]
    frozen = cohorts["frozen_run"]
    if frozen is not None:
        print(f"\nFrozen outcomes: {frozen['task']} | {frozen['model']} | {frozen['model_version']}")
    for role in ("all", "retained"):
        m = cohorts[role]
        display = "score unavailable" if m["correct"] is None else (
            "no defined accuracy" if m["accuracy"] is None else
            f"{m['correct']}/{m['n']} correct ({m['accuracy']:.1%})"
        )
        print(f"  {role}: n={m['n']}, {display}")
    shift = cohorts["accuracy_shift_percentage_points"]
    if shift is not None:
        print(f"  Accuracy difference: {shift:+.1f} percentage points")
    print(cohorts["interpretation"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--threshold", type=threshold_value, default="0.72")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--expect-train-sha256")
    parser.add_argument("--expect-test-sha256")
    parser.add_argument("--json", dest="as_json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = make_report(args)
    except ScopeError as exc:
        print(f"splitscope: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        show(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
