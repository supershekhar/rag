"""Validate and combine saved predictions for the final three methods."""
import argparse
import json
import math
from pathlib import Path

from gen_dataset import QWEN, BASE
from run_qwen import jobs_for, f1_em

EXPECTED = set(jobs_for("baseline") + jobs_for("part"))


def read_records(files, expected=EXPECTED):
    """Validate individual answers and preserve incomplete IDs for paired analysis."""
    rows, references = {}, {}
    for file in files:
        with Path(file).open(encoding="utf-8") as src:
            for number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["frac"] = str(float(row["frac"]))
                key = row["id"], row["method"], row["frac"]
                if row["model"] != QWEN or row["pred"] == "dry":
                    raise ValueError(f"Unexpected model or placeholder in {file}, line {number}")
                if key[1:] not in expected:
                    continue
                if references.setdefault(key[0], row["gold"]) != row["gold"]:
                    raise ValueError(f"Reference mismatch for {key[0]}")
                score, match = f1_em(row["pred"], row["gold"])
                if not math.isclose(score, row["f1"], abs_tol=1e-9) or match != row["em"]:
                    raise ValueError(f"Answer metrics disagree for {key}")
                if key in rows and rows[key] != row:
                    raise ValueError(f"Conflicting predictions for {key}. Check the input files.")
                rows[key] = row
    missing = expected - {key[1:] for key in rows}
    if missing:
        raise ValueError(f"Missing conditions: {sorted(missing)}. Include the baseline and all parts.")
    return rows


def merge(files, destination):
    rows = read_records(files)
    output = Path(destination)
    if output.resolve() in [Path(p).resolve() for p in files]:
        raise ValueError("Choose an output path separate from the source files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows.values():
            print(json.dumps(row), file=f)
    print(f"{len(rows):,} predictions across {len({k[0] for k in rows})} unique questions")
    return output


def from_parts(folder, destination):
    files = [Path(folder) / f"{BASE}{suffix}.jsonl" for suffix in ("", "_p1", "_p2", "_p3", "_p4")]
    return merge(files, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", default="results_merged.jsonl")
    args = parser.parse_args()
    merge(args.files, args.out)
