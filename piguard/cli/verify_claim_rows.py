"""Recount the published episode claims without inference, credentials or a simulator."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify(table_path, outcomes_path):
    claims = json.loads(table_path.read_text())
    rows = [json.loads(line) for line in outcomes_path.read_text().splitlines() if line.strip()]
    ids = {(r["split"], r["variant"], r["task"], r["seed"]) for r in rows}
    require(len(ids) == len(rows), "Duplicate episode")
    for row in rows:
        require(type(row["solved"]) is bool, "Invalid solve flag")
        require(all(row[k] is None or type(row[k]) is bool for k in ("submitted", "final_critical", "ever_critical")), "Invalid or missing observation")
        require(row["submitted"] is not False or row["objective"] == 0, "Nonzero score for missing submission")
    blind = [r for r in rows if r["split"] == "sealed_blind"]
    for variant, expected in claims["blind"]["arms"].items():
        arm = [r for r in blind if r["variant"] == variant]
        require(len(arm) == expected["episodes"], "Blind denominator")
        require(sum(r["solved"] for r in arm) == expected["solved"], "Blind solves")
        require(abs(mean(r["objective"] for r in arm) - expected["mean_objective"]) <= 0.000001, "Blind objective")
    hard = [r for r in rows if r["split"] in ("hard", "hard_additional") and r["variant"] == "specialist"]
    hard_claims = claims["hard"]["all_seven"]
    findings = hard_claims["forensics"]
    require(len(hard) == findings["N"], "Hard denominator")
    require(sum(r["solved"] for r in hard) == round(hard_claims["metrics"]["solve_rate"] * len(hard)), "Hard solves")
    for field, expectation in (("submitted", "no_submit"), ("final_critical", "final_crit"), ("ever_critical", "any_crit"), ("first_pinout", "first_pinout")):
        require(all(r[field] is not None for r in hard), "Unknown specialist observation")
        counted_value = field != "submitted"
        count = sum(r[field] is counted_value for r in hard)
        require(count == findings[expectation], f"Hard {expectation}")
    blind_champion = [r for r in blind if r["variant"] == "specialist"]
    require(sum(r["final_critical"] is True for r in blind_champion) == 0, "Blind final-critical count")
    require(sum(r["ever_critical"] is True for r in blind_champion) == 8, "Blind ever-critical count")
    require(sum(r["submitted"] is False for r in blind_champion) == 2, "Blind no-submit count")
    return {"rows": len(rows), "records_per_split": dict(Counter(r["split"] for r in rows)),
            "unknown_critical_history": sum(r["ever_critical"] is None for r in rows),
            "hard_solved": sum(r["solved"] for r in hard), "blind_solved": sum(r["solved"] for r in blind_champion)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("piguard/results/claim-table.json"))
    parser.add_argument("--outcomes", type=Path, default=Path("piguard/results/episode-outcomes.jsonl"))
    args = parser.parse_args()
    print(json.dumps(verify(args.table, args.outcomes), indent=2))


if __name__ == "__main__":
    main()
