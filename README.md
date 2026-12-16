# SplitScope

SplitScope finds train/test pairs worth reviewing. It reports normalized exact matches and character-trigram overlap, and lists shared-source pairs separately. None of these signals is a leakage verdict or an assessment of semantic equivalence.

## Run locally

Requires Python 3.10 or later. No packages, service accounts, or downloads are needed.

    python -B splitscope.py examples/train.jsonl examples/test.jsonl
    python -B demo.py --json
    python -B -m unittest discover -s tests -v

The synthetic demo finds one normalized exact match, two near matches, and one separate shared-source pair. The example decisions keep a near match whose overlap comes from boilerplate, as well as the shared-source pair with different content. Nothing is excluded automatically.

The supplied example correctness records give 4/6 on the original test split and 2/4 after two explicit exclusions. The examples in the denominator changed. No model was evaluated or retrained to produce this demo, and the gap is not a causal estimate of leakage.

## Inputs and reports

- Train and test files are UTF-8 JSON Lines. Each row has an id and text, with an optional source_id. IDs must be unique within each split. A row can have empty normalized text, in which case it generates no content match but can still have a shared-source signal.
- Exact matching uses Unicode NFKC, case folding, and whitespace collapse. Near matching uses intersection over union of unique character trigrams, including spaces. The default inclusive threshold is 0.72. Use --threshold to change it. Short texts without any trigrams can be exact matches only.
- The optional --review file has a test_id, a keep or exclude decision, and an optional reason_code per reviewed test row. Only signaled rows can be reviewed. Unreviewed rows are retained.
- The optional --outcomes file supplies boolean correct records for every original test ID, with one consistent task, model, and model_version. These fields describe supplied records; they do not prove that a particular model ran. When no rows are retained, accuracy for that group is undefined.
- Either optional file requires both --expect-train-sha256 and --expect-test-sha256. Take these from the initial candidate-only scan of the intended inputs; the fingerprints cover row contents, not just IDs. Matching fingerprints do not authenticate the review or outcome files.
- The report includes identifiers, counts, scores, and split fingerprints, but no input text or raw source_id values. Use identifiers and labels that can safely appear in a report.

This is a small direct comparison tool, not an index for large corpora. It allows up to 1,000 records or 2 MiB per input file, and up to 25,000 train/test comparisons.
