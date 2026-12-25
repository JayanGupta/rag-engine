"""Summarise usage exports from paired user-authorised coding runs."""

import csv, sys, json
from collections import defaultdict
from statistics import mean


def compare(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ["agent", "model", "revision", "task", "repeat"])
        arm = row["arm"]
        if arm not in ("baseline", "engine") or arm in pairs[key]:
            raise ValueError("Invalid or duplicate arm")
        if row["passed"] not in ("0", "1"):
            raise ValueError("Expected passed=0 or 1")
        pairs[key][arm] = row
    if any(len(v) != 2 for v in pairs.values()):
        raise ValueError("Missing comparison arm")
    groups = defaultdict(list)
    for key, v in pairs.items():
        groups[key[:3]].append(v)
    result = []
    for key, trials in groups.items():
        record = dict(agent=key[0], model=key[1], revision=key[2], pairs=len(trials))
        for arm in ("baseline", "engine"):
            attempts = [trial[arm] for trial in trials]
            fields = ("input_tokens", "output_tokens")
            known = all(r[f].strip() for r in attempts for f in fields)
            record[arm] = dict(
                pass_rate=mean(int(r["passed"]) for r in attempts),
                mean_tokens=mean(sum(int(r[f]) for f in fields) for r in attempts)
                if known
                else None,
            )
        result.append(record)
    return result


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        print(json.dumps(compare(csv.DictReader(f)), indent=2))
