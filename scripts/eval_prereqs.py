"""Measure how often the prerequisite converter gets the rule right.

Compares parsed/prereqs_llm.json against the hand-labeled answers in
tests/gold_prereqs.json, one row per unique catalog sentence.

  python3 -m scripts.eval_prereqs              # score the saved file as-is
  python3 -m scripts.eval_prereqs --recheck    # re-run today's safety checks on
                                               # the saved answers (no LLM needed)

Two scores:
  strict        the whole tree matches, including the non-course paths
  courses-only  the course logic matches ({"other"} paths ignored); this is
                what decides yes/no in the solver
A rejected answer counts as wrong for accuracy, but it is SAFE: the course
just stays "unverified". The dangerous number is "accepted but wrong".
"""

import argparse
import json
from pathlib import Path

from app.llm.prereq_parser import canonical, parse_prereq

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "tests" / "gold_prereqs.json"
PARSED = ROOT / "course_data" / "parsed" / "prereqs_llm.json"


def load_gold():
    return json.loads(GOLD.read_text())["answers"]


def gold_for(text, gold):
    """The labeled answer for a sentence: exact match, else longest prefix."""
    best = None
    for g in gold:
        hit = text == g["starts"] if g.get("exact") else text.startswith(g["starts"])
        if hit and (best is None or len(g["starts"]) > len(best["starts"])):
            best = g
    return best


def recheck(entry):
    """Send a saved answer back through parse_prereq (with the current checks)."""
    if entry["status"] == "ok":
        answer = {"requirement": entry["tree"], "conditions": entry.get("conditions", []),
                  "uncertain": entry.get("uncertain", False)}
        raw = json.dumps(answer)
    else:
        raw = entry.get("raw", "")
    return parse_prereq(entry["text"], llm=lambda _text: raw)


def evaluate(parsed, gold, use_recheck=False, verbose=True):
    seen = {}
    for term, courses in parsed.items():
        for cid, entry in courses.items():
            seen.setdefault(entry["text"], (cid, entry))

    rows = []
    for text, (cid, entry) in seen.items():
        g = gold_for(text, gold)
        if g is None:
            print(f"  (no gold label for {cid}: {text[:60]!r})")
            continue
        result = recheck(entry) if use_recheck else entry
        accepted = result["status"] == "ok"
        strict = accepted and canonical(result["tree"]) == canonical(g["tree"])
        loose = accepted and canonical(result["tree"], drop_other=True) == canonical(g["tree"], drop_other=True)
        rows.append({"course": cid, "accepted": accepted, "strict": strict, "loose": loose,
                     "uncertain": accepted and result.get("uncertain", False),
                     "ambiguous": g.get("ambiguous", False),
                     "reason": result.get("reason", ""),
                     "got": result.get("tree"), "want": g["tree"]})

    n = len(rows)
    acc = sum(r["accepted"] for r in rows)
    strict = sum(r["strict"] for r in rows)
    loose = sum(r["loose"] for r in rows)
    bad = [r for r in rows if r["accepted"] and not r["loose"]]
    flagged_bad = sum(r["uncertain"] for r in bad)

    print(f"Unique sentences:        {n}")
    print(f"Accepted:                {acc}/{n}  (rejected ones stay 'unverified')")
    print(f"Correct, strict:         {strict}/{n}  ({strict / n:.0%})")
    print(f"Correct, courses-only:   {loose}/{n}  ({loose / n:.0%})")
    print(f"Accepted but WRONG:      {len(bad)}/{n}  (of these, flagged uncertain: {flagged_bad})")
    if verbose:
        for r in bad:
            amb = "  [gold is ambiguous]" if r["ambiguous"] else ""
            flag = "  [uncertain]" if r["uncertain"] else ""
            print(f"\n  x {r['course']}{amb}{flag}\n    got:  {json.dumps(r['got'])}\n    want: {json.dumps(r['want'])}")
        rejected = [r for r in rows if not r["accepted"]]
        if rejected:
            print("\nRejected (safe):")
            for r in rejected:
                print(f"  - {r['course']}: {r['reason']}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--parsed", default=str(PARSED))
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    evaluate(json.loads(Path(args.parsed).read_text()), load_gold(), args.recheck, not args.quiet)
