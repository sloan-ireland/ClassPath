"""Run from the ClassPath root: python stress_test.py"""
import contextlib
import json
import os
import time
from pathlib import Path

from app.llm.constraint_extractor import extract_constraints

PROMPTS = [
    ("Basic extraction", "For Fall 2026, I need CSCI 235 and CSCI 260. I want 12 to 16 credits and no Fridays."),
    ("Different ID formats", "I need CSCI23500 and csci-260 for Fall 2026. Between 6 and 12 credits."),
    ("Course names", "For Fall 2026, I need Artificial Intelligence and Natural Language Processing. I want 6 to 12 credits."),
    ("Direct academic interests", "For Fall 2026, I want courses related to artificial intelligence and machine learning. Between 12 and 16 credits."),
    ("Indirect academic interests", "For Fall 2026, I want to learn how computers communicate with each other. Between 6 and 12 credits."),
    ("Multiple implicit interests", "I'm interested in building intelligent agents that can understand human language. For Fall 2026, I want 6 to 12 credits."),
    ("Semester-specific retrieval", "For Spring 2027, I want courses related to image recognition and computer vision. Between 6 and 12 credits."),
    ("Exact + semantic", "For Fall 2026, I absolutely need CSCI 235, but I also want courses related to artificial intelligence. Between 12 and 16 credits."),
    ("Multiple academic interests", "For Fall 2026, I need CSCI 260, and I'm interested in networking and machine learning. Between 12 and 15 credits."),
    ("Required vs. optional", "For Fall 2026, I need CSCI 235, would prefer CSCI 260, and want courses related to AI. Between 9 and 15 credits."),
    ("Completed courses", "For Fall 2026, I've already completed CSCI 135, CSCI 150, and CSCI 235. I need CSCI 260. Between 6 and 12 credits."),
    ("Completed course exclusion", "For Fall 2026, I want AI-related courses, but I've already taken CSCI 350. Between 6 and 12 credits."),
    ("Negative constraints", "For Fall 2026, I need CSCI 235, but I absolutely do not want to take CSCI 260. Between 9 and 15 credits."),
    ("Complex constraints", "For Fall 2026, I need CSCI 235. I want exactly 15 credits, no Mondays or Fridays, and classes between 11 AM and 4:30 PM."),
    ("Indirect time constraints", "For Fall 2026, I need CSCI 260. I work until noon, so I can only attend classes starting at 1 PM or later. Between 9 and 12 credits."),
    ("Natural language constraints", "For Fall 2026, I need CSCI 235. At least 12 credits but no more than 15. Keep my Wednesdays free, and I don't want evening classes after 5."),
    ("Missing information", "I want to take AI next semester."),
    ("Broad request", "Make me a good schedule for Fall 2026. I want 12 to 15 credits."),
    ("Contradictory constraints", "For Fall 2026, I need CSCI 235. I want at least 18 credits but no more than 12."),
    ("Unverified course", "For Fall 2026, I need CSCI 99999 and courses related to quantum artificial intelligence. Between 12 and 15 credits."),
]


def main():
    model = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    prefix = Path(f"stress_test_{model.replace(':', '_').replace('/', '_')}_{stamp}")
    report = prefix.with_suffix(".json")
    log = prefix.with_suffix(".log")
    results = []
    print(f"Model: {model} | Tests: {len(PROMPTS)}", flush=True)
    print(f"Detailed retrieval and LLM logs: {log}", flush=True)
    with log.open("w", encoding="utf-8") as debug:
        for number, (name, prompt) in enumerate(PROMPTS, 1):
            print(f"\n[{number}/{len(PROMPTS)}] {name}", flush=True)
            print(prompt, flush=True)
            debug.write(f"\n{'=' * 60}\nTest {number}: {name}\n{prompt}\n")
            debug.flush()
            entry = {"test": number, "name": name, "prompt": prompt}
            start = time.perf_counter()
            try:
                with contextlib.redirect_stdout(debug), contextlib.redirect_stderr(debug):
                    result = extract_constraints(prompt)
                    entry["output"] = result.model_dump(mode="json")
                entry["status"] = "returned"
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["elapsed_seconds"] = round(time.perf_counter() - start, 3)
            results.append(entry)
            debug.flush()
            print(json.dumps(entry.get("output", entry.get("error")), indent=2))
            print(f"{entry['status']} | {entry['elapsed_seconds']:.3f}s", flush=True)
            # Save after each case so completed results survive interruptions.
            report.write_text(json.dumps({"model": model, "results": results}, indent=2), encoding="utf-8")
    returned = sum(r["status"] == "returned" for r in results)
    print(f"\nReturned: {returned}/{len(PROMPTS)} | Exceptions: {len(results) - returned}")
    print("Returned does not mean correct; review outputs against the prompts.")
    print(f"Results: {report}\nDebug logs: {log}")


if __name__ == "__main__":
    main()
