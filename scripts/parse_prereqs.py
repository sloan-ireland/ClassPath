"""Run the LLM prerequisite converter over the course data.

Two modes (run from the ClassPath folder, with Ollama running):

  python -m scripts.parse_prereqs --evaluate
      Accuracy check. Takes courses that ALREADY have a real checklist,
      gives the LLM only their sentence, and compares the answers.
      Changes nothing. Run this first.

  python -m scripts.parse_prereqs
      Converts every text-only prerequisite and saves the results to
      course_data/parsed/prereqs_llm.json, which the solver reads.
      Open that file and review it before committing.

Add --limit 5 to try a few courses first.
"""

import argparse
import glob
import json
import time
from pathlib import Path

from app.llm.prereq_parser import canonical, parse_prereq
from csp_solver import LLM_PREREQS_FILE

DATA_DIR = Path(__file__).resolve().parent.parent / "course_data"
OUT_PATH = DATA_DIR / LLM_PREREQS_FILE


def iter_courses():
    for path in sorted(glob.glob(str(DATA_DIR / "*.json"))):
        data = json.loads(Path(path).read_text())
        for course in data["courses"]:
            yield data["term"], course


def is_structured(prereq):
    return isinstance(prereq, dict) and ("all" in prereq or "any" in prereq)


def evaluate(limit):
    """Compare LLM answers with the known checklists. 'other' items
    (placement exams etc.) are ignored, since the known checklists never
    contain them."""
    seen, cases = set(), []
    for term, course in iter_courses():
        prereq = course.get("prerequisites")
        if is_structured(prereq) and prereq.get("text") and course["course_id"] not in seen:
            seen.add(course["course_id"])           # same course in both terms: test once
            cases.append((course["course_id"], prereq))
    cases = cases[:limit] if limit else cases

    correct, rejected, wrong = 0, [], []
    start = time.time()
    for i, (cid, prereq) in enumerate(cases, 1):
        result = parse_prereq(prereq["text"])
        if result["status"] != "ok":
            rejected.append((cid, result["reason"]))
            mark = "REJECTED"
        elif canonical(result["tree"], drop_other=True) == canonical(prereq, drop_other=True):
            correct += 1
            mark = "ok"
        else:
            wrong.append((cid, prereq["text"][:100], result["tree"],
                          {k: v for k, v in prereq.items() if k != "text"}))
            mark = "WRONG"
        print(f"[{i}/{len(cases)}] {cid:<11} {mark}")

    n = len(cases)
    print(f"\nAccuracy: {correct}/{n} correct ({100 * correct / n:.0f}%)  "
          f"| wrong: {len(wrong)}  | rejected by safety checks: {len(rejected)}  "
          f"| {time.time() - start:.0f}s")
    for cid, text, got, expected in wrong:
        print(f"\nWRONG {cid}\n  text:     {text}\n  LLM:      {json.dumps(got)}"
              f"\n  expected: {json.dumps(expected)}")
    for cid, reason in rejected:
        print(f"\nREJECTED {cid}: {reason}")


def convert(limit):
    """Convert every text-only prerequisite and save the results."""
    todo = [(term, c) for term, c in iter_courses()
            if isinstance(c.get("prerequisites"), dict)
            and not is_structured(c["prerequisites"]) and c["prerequisites"].get("text")]
    todo = todo[:limit] if limit else todo

    results, cache = {}, {}
    for i, (term, course) in enumerate(todo, 1):
        text = course["prerequisites"]["text"]
        if text not in cache:                       # same sentence in both terms: ask once
            cache[text] = parse_prereq(text)
        result = {**cache[text], "text": text}
        results.setdefault(term, {})[course["course_id"]] = result
        flag = " (uncertain - check this one)" if result.get("uncertain") else ""
        print(f"[{i}/{len(todo)}] {term} {course['course_id']:<11} {result['status']}{flag}")

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    flat = [r for term in results.values() for r in term.values()]
    print(f"\nSaved {OUT_PATH.relative_to(DATA_DIR.parent)}: "
          f"{sum(r['status'] == 'ok' for r in flat)} ok, "
          f"{sum(r['status'] != 'ok' for r in flat)} rejected, "
          f"{sum(bool(r.get('uncertain')) for r in flat)} marked uncertain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluate", action="store_true",
                        help="measure accuracy on courses with known checklists")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N courses")
    args = parser.parse_args()
    evaluate(args.limit) if args.evaluate else convert(args.limit)
