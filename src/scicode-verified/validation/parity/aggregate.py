"""Fail-closed aggregation for two matched agent cohorts; does not invoke any model."""
import argparse, json, math, statistics
from itertools import product
from pathlib import Path

def aggregate(plan, records, *, allow_proposal=False):
    if plan.get("status") != "team_confirmed" and not allow_proposal:
        raise ValueError("Model parity plan not team-confirmed")
    ids = plan["cohort"]
    sides = plan["sides"]
    n = plan["runs_per_side"]
    if sides != ["original", "harbor"] or n < 2 or not ids:
        raise ValueError("Invalid paired plan")
    expected = set(product(sides, range(1, n + 1), ids))
    seen = {}
    for row in records:
        key = (row["side"], row["run"], row["task_id"])
        if key not in expected or key in seen:
            raise ValueError(f"Unknown or duplicate attempt: {key}")
        if (row.get("reward_valid") is not True or row.get("exception_present") is not False or
            row.get("source") != plan["source"] or row.get("agent") != plan["agent"] or
            row.get("model") != plan["model"] or row.get("background") != plan["background"] or
            row.get("configuration_sha256") != plan.get("configuration_sha256") or
            not plan.get("configuration_sha256")):
            raise ValueError(f"Invalid or unmatched attempt: {key}")
        outcomes = row["steps"]
        if set(outcomes) != set(ids[key[2]]) or any(type(v) is not bool for v in outcomes.values()):
            raise ValueError(f"Incomplete/invalid step vector: {key}")
        if not row.get("submission_sha256") or not row.get("result_sha256"):
            raise ValueError(f"Missing receipt identity: {key}")
        seen[key] = outcomes
    if set(seen) != expected:
        raise ValueError(f"Missing {len(expected - set(seen))} planned attempts; no parity metric")
    out = {}
    for side in sides:
        results = []
        for run in range(1, n+1):
            scores = [list(seen[side,run,p].values()) for p in ids]
            results.append({"run":run,"step_micro":sum(map(sum,scores))/sum(map(len,scores)),
                            "problem_accuracy":sum(all(x) for x in scores)/len(scores),
                            "step_macro":statistics.mean(sum(x)/len(x) for x in scores)})
        out[side] = {"runs":results}
        for m in ("step_micro","problem_accuracy","step_macro"):
            v = [r[m] for r in results]
            out[side][m] = {"mean":statistics.mean(v),"sample_sem":statistics.stdev(v)/math.sqrt(n),
                            "min":min(v),"max":max(v)}
    out["range_overlap"] = {m:max(out[s][m]["min"] for s in sides) <= min(out[s][m]["max"] for s in sides)
                            for m in ("step_micro","problem_accuracy","step_macro")}
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plan",required=True)
    p.add_argument("--receipts",required=True)
    a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text())
    records=[json.loads(x) for x in Path(a.receipts).read_text().splitlines() if x.strip()]
    print(json.dumps(aggregate(plan,records),indent=2))
if __name__=="__main__":
    main()
