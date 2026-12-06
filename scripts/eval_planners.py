"""Compare schedule planners (CSP, LLM-only, RL next) on the same student requests.

Every planner gets the SAME PlanningRequest and the SAME course data, and its
schedules are checked and scored HERE, by code that does not trust the planner:

  valid    no time clashes, credits in range, every required course present,
           no course with missing prereqs, one section of each required component
  penalty  the same heuristic for everyone (csp_solver.score_schedule), lower = better
  runtime  wall-clock time for the planner call

Run from the ClassPath folder (no Ollama or Supabase needed):

  python3 -m scripts.eval_planners            # table in the terminal (Supabase data)
  python3 -m scripts.eval_planners --save     # also writes results/eval_planners.{md,json}
  python3 -m scripts.eval_planners --source json   # offline, course_data/*.json
  python3 -m scripts.eval_planners --llm      # add the LLM-only baseline (needs Ollama)
  python3 -m scripts.eval_planners --ablation # CSP with one speed-up switched off at a time

--llm: Qwen gets the same request and the same course/section list and is asked
to write the schedules itself, with no solver. Its answers go through the same
checker, so the table shows how often an LLM alone breaks a hard rule.
--ablation: same scenarios, CSP with MRV / forward checking / merging of
same-time sections switched off one at a time. Shows how much search each
piece saves (nodes, runtime) and that the answers stay valid.

Adding the RL planner (Sloan): write a function with the same shape as
`csp_planner` below and add it to PLANNERS. It must return
{"schedules": [...], "report": {...}} where each schedule has
"sections": [{"course": "CSCI 23500", "section": "6008"}, ...].
Anything else in the output is ignored, so the RL planner can't grade itself.
"""

import argparse
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

from app import scheduler
from app.scheduler import get_courses
from app.schemas import PlanningRequest
# Only data helpers and the scoring formula come from the solver. The rule
# checks below (time clashes, prereqs) are written separately on purpose, so a
# bug in the solver's own checks can't also hide in the grader.
from csp_solver import (DEFAULT_PREFS, Option, eligibility, normalize_course_id,
                        score_schedule, section_blocks, solve)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# A student who finished the intro sequence (used in several scenarios).
INTRO_DONE = ["CSCI 12700", "CSCI 13500", "CSCI 15000", "CSCI 16000", "MATH 15000"]

# expect: "schedule" = a valid schedule exists; "none" = the right answer is
# "no schedule" (e.g. a missing prereq), and the planner should say so.
SCENARIOS = [
    {"name": "Typical sophomore", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500", "CSCI 26000", "MATH 15500"],
                 "optional": ["CSCI 26500", "STAT 21300"],
                 "completed": INTRO_DONE, "min_credits": 12, "max_credits": 16}},
    {"name": "First-year, many sections", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["MATH 12550", "STAT 11300", "CSCI 12700"],
                 "optional": ["CSCI 15000"],
                 "completed": ["MATH 12500"], "min_credits": 9, "max_credits": 15}},
    {"name": "Same, no Mon/Fri, 11am-5pm", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["MATH 12550", "STAT 11300", "CSCI 12700"],
                 "optional": ["CSCI 15000"],
                 "completed": ["MATH 12500"], "min_credits": 9, "max_credits": 15,
                 "prefs": {"earliest_start": "11:00", "latest_end": "17:00",
                           "avoid_days": ["Mon", "Fri"]}}},
    {"name": "Lecture + recitation", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 13500", "CSCI 15000"],
                 "completed": ["CSCI 12700", "MATH 12500"],
                 "min_credits": 6, "max_credits": 12}},
    {"name": "Tight credit range", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500"],
                 "optional": ["CSCI 26000", "CSCI 26500", "STAT 21300", "MATH 15500"],
                 "completed": INTRO_DONE, "min_credits": 9, "max_credits": 10}},
    {"name": "Spring 2027 sophomore", "expect": "schedule",
     "request": {"term": "2027-spring",
                 "required": ["CSCI 23500", "CSCI 26000"],
                 "optional": ["CSCI 26500", "MATH 15500", "STAT 21300"],
                 "completed": INTRO_DONE, "min_credits": 9, "max_credits": 15,
                 "prefs": {"avoid_days": ["Fri"]}}},
    {"name": "Missing prereq (should fail)", "expect": "none",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 33500"], "completed": [],
                 "min_credits": 0, "max_credits": 18}},
    {"name": "Two blocked courses (should fail)", "expect": "none",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500", "CSCI 26000"],
                 "completed": ["CSCI 13500", "CSCI 15000"],
                 "min_credits": 0, "max_credits": 18}},
]


# ---------------------------------------------------------------------------
# Planners: each takes (request, courses, top_k) and returns
# {"schedules": [...], "report": {...}}

def csp_planner(request, courses, top_k=3):
    prefs = {k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}
    schedules, report = solve(courses, required=request.required,
                              optional=request.optional, completed=request.completed,
                              min_credits=request.min_credits,
                              max_credits=request.max_credits,
                              prefs=prefs, top_k=top_k)
    return {"schedules": schedules, "report": report}


PLANNERS = {
    "CSP": csp_planner,
    # "RL": rl_planner,   # Sloan: add here, same inputs and output shape
}


# ---------------------------------------------------------------------------
# Ablation: the CSP with one speed-up switched off at a time

ABLATION_NODE_LIMIT = 2_000_000   # 10x the app's limit, so slow variants can finish

ABLATIONS = {
    "Full CSP": {},
    "No MRV": {"use_mrv": False},
    "No forward checking": {"forward_checking": False},
    "No same-time merging": {"merge_times": False},
    "Plain backtracking": {"use_mrv": False, "forward_checking": False,
                           "merge_times": False},
}


def csp_variant(switches):
    def plan(request, courses, top_k=3):
        prefs = {k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}
        schedules, report = solve(courses, required=request.required,
                                  optional=request.optional, completed=request.completed,
                                  min_credits=request.min_credits,
                                  max_credits=request.max_credits, prefs=prefs,
                                  top_k=top_k, max_nodes=ABLATION_NODE_LIMIT, **switches)
        return {"schedules": schedules, "report": report}
    return plan


ABLATION_PLANNERS = {name: csp_variant(sw) for name, sw in ABLATIONS.items()}


# ---------------------------------------------------------------------------
# LLM-only baseline: Qwen writes the schedule itself, no solver

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3:4b")

LLM_SYSTEM_PROMPT = """You build college class schedules.

You get a student's request and every section of the courses they asked about.
Hard rules (a schedule that breaks any of them is wrong):
- Include every required course. Optional courses may be added or left out.
- For each course you include, pick exactly ONE section of EACH required
  component (for example one lecture and one recitation).
- No two chosen sections may meet at overlapping times on the same day.
- Total credits must be within the student's credit range.
- Do not include a course whose prerequisites the student has not completed.
- If a required course's prerequisites are not met, no valid schedule exists:
  return {"schedules": []}.
Soft preferences (follow when you can): fewer days on campus, short gaps,
the student's time window and days to avoid.

Return up to 3 different schedules, best first, as JSON only:
{"schedules": [{"sections": [{"course": "CSCI 23500", "section": "6008"}, ...]}, ...]}
Use course IDs and section IDs exactly as listed."""


def describe_prereqs(course):
    prereq = course.get("prerequisites")
    if prereq is None:
        return "none listed"
    if prereq.get("text"):
        return prereq["text"]
    return json.dumps({k: v for k, v in prereq.items() if k != "text"})


def describe_section(sec):
    times = [f"{'/'.join(m['days'])} {m['start']}-{m['end']}" if m["start"]
             else sec["schedule_type"] for m in sec["meetings"]] or [sec["schedule_type"]]
    return f"    section {sec['id']} ({sec['type']}): {', '.join(times)}"


def llm_prompt(request, courses):
    """The same information the CSP gets, written out as text."""
    p = request.prefs
    lines = [f"Term: {request.term}",
             f"Required courses: {', '.join(request.required) or 'none'}",
             f"Optional courses: {', '.join(request.optional) or 'none'}",
             f"Completed courses: {', '.join(request.completed) or 'none'}",
             f"Credits: {request.min_credits} to {request.max_credits}",
             f"Preferences: earliest start {p.earliest_start or 'any'}, "
             f"latest end {p.latest_end or 'any'}, "
             f"avoid days {', '.join(p.avoid_days) or 'none'}",
             "", "Courses:"]
    for raw in request.required + request.optional:
        cid = normalize_course_id(raw)
        course = courses.get(cid)
        if course is None:
            lines.append(f"{cid}: not offered this term")
            continue
        lines.append(f"{cid}: {course['credits']} credits; components: "
                     f"{', '.join(course['required_components'])}; "
                     f"prerequisites: {describe_prereqs(course)}")
        lines += [describe_section(s) for s in course["sections"]]
    return "\n".join(lines)


LLM_MAX_TOKENS = 4096   # qwen3 reasons out loud before answering, so it needs room


def call_qwen(system, user, think=False):
    # Room for the prompt (~3 characters per token) plus the answer.
    needed = (len(system) + len(user)) // 3 + LLM_MAX_TOKENS
    num_ctx = 4096 if needed <= 4096 else (8192 if needed <= 8192 else 12288)
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL_NAME,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        # No "format": "json": with qwen3 it can make the model loop. We pull
        # the JSON out of the answer ourselves instead.
        "stream": False, "think": think,
        # The model reasons first, then writes the JSON; stop it if it never gets there.
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": LLM_MAX_TOKENS},
    }, timeout=600)
    if not response.ok:
        if "repeat limit" in response.text:
            # The model got stuck repeating itself: that's the model failing
            # the task, so it's recorded as unreadable output, not a crash.
            raise ModelLooped(response.text)
        raise SystemExit(f"Ollama error {response.status_code} (num_ctx={num_ctx}): "
                         f"{response.text}")
    return response.json()["message"]["content"]


class ModelLooped(Exception):
    pass


def extract_json(raw):
    """The first JSON object with a "schedules" key in a model answer.
    Skips <think> blocks, ``` fences, words before it and anything written
    after it. Also accepts single quotes ({'schedules': ...}), since we're
    grading the schedule, not the formatting."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for text in (raw, raw.replace("'", '"')):
        for i, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "schedules" in obj:
                return obj
    raise ValueError("no readable {\"schedules\": ...} object in the answer")


def llm_only_planner(request, courses, top_k=3, llm=call_qwen, think=False):
    """One call, no retries, no repairs: this is the 'LLM alone' baseline.
    Output we can't read counts as no schedule, with the error in the report."""
    report = {}
    raw = ""
    try:
        raw = llm(LLM_SYSTEM_PROMPT, llm_prompt(request, courses), think=think)
        report["llm_raw"] = raw[-6000:]   # the end, where the JSON should be
        schedules = extract_json(raw).get("schedules", [])
        schedules = [{"sections": [{"course": str(e["course"]), "section": str(e["section"])}
                                   for e in s["sections"]]}
                     for s in schedules[:top_k]]
    except requests.RequestException:
        raise   # Ollama not running: stop, don't record it as a model mistake
    except Exception as error:
        report["llm_error"] = f"{type(error).__name__}: {error}"
        schedules = []
    return {"schedules": schedules, "report": report}


# ---------------------------------------------------------------------------
# Independent checks: rebuild every schedule from the course data.
# Written without the solver's blocks_overlap / check_prereq / eligibility.

def _mins(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def sections_clash(a, b):
    """True if two sections share a day and their times overlap.
    Back-to-back (one ends 14:15, the other starts 14:15) is not a clash.
    Meetings without a time (online, unknown) can't clash."""
    for ma in a["meetings"]:
        for mb in b["meetings"]:
            if ma["start"] is None or mb["start"] is None:
                continue
            if not set(ma["days"]) & set(mb["days"]):
                continue
            if _mins(ma["start"]) < _mins(mb["end"]) and _mins(mb["start"]) < _mins(ma["end"]):
                return True
    return False


def prereqs_definitely_missing(course, completed):
    """True only when the student certainly lacks the prereqs. Unknown or
    unparsed prereqs are not counted as missing (same policy as the app: allowed
    with a warning)."""
    prereq = course.get("prerequisites")
    if prereq is None:
        return False
    tree = prereq if ("all" in prereq or "any" in prereq) else \
        (course.get("llm_prerequisites") or {}).get("tree")
    if tree is None:
        return False

    def met(node):   # True / False / None (can't tell)
        if isinstance(node, str):
            return normalize_course_id(node) in completed
        if "other" in node:
            return None
        if "all" in node:
            parts = [met(x) for x in node["all"]]
            return False if False in parts else (None if None in parts else True)
        if "any" in node:
            parts = [met(x) for x in node["any"]]
            return True if True in parts else (None if None in parts else False)
        return True

    return met(tree) is False

def lookup_sections(sched, courses):
    """{course_id: [section dicts]} from a schedule's (course, section) pairs.
    Raises KeyError if the planner named a course or section that doesn't exist."""
    picked = {}
    for entry in sched["sections"]:
        cid = normalize_course_id(entry["course"])
        sec = next(s for s in courses[cid]["sections"] if s["id"] == str(entry["section"]))
        picked.setdefault(cid, []).append(sec)
    return picked


def check_schedule(sched, request, courses):
    """Return a list of rule violations (empty = valid)."""
    try:
        picked = lookup_sections(sched, courses)
    except (KeyError, StopIteration):
        return ["names a course or section that doesn't exist"]

    problems = []
    completed = {normalize_course_id(c) for c in request.completed}
    allowed = {normalize_course_id(c) for c in request.required + request.optional}

    for cid in (normalize_course_id(r) for r in request.required):
        if cid not in picked:
            problems.append(f"required {cid} missing")
    for cid, secs in picked.items():
        if cid not in allowed:
            problems.append(f"{cid} was not requested")
        if sorted(s["type"] for s in secs) != sorted(courses[cid]["required_components"]):
            problems.append(f"{cid} needs one each of {courses[cid]['required_components']}")
        if prereqs_definitely_missing(courses[cid], completed):
            problems.append(f"{cid} prereqs not met")

    credits = sum(courses[cid]["credits"] for cid in picked)
    if not request.min_credits <= credits <= request.max_credits:
        problems.append(f"{credits} credits outside {request.min_credits}-{request.max_credits}")

    all_secs = [(cid, s) for cid, secs in picked.items() for s in secs]
    for (ca, a), (cb, b) in itertools.combinations(all_secs, 2):
        if sections_clash(a, b):
            problems.append(f"time clash: {ca} sec {a['id']} vs {cb} sec {b['id']}")
    return problems


def penalty(sched, request, courses):
    """Score with the shared heuristic, recomputed here (not taken from the planner)."""
    prefs = {**DEFAULT_PREFS,
             **{k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}}
    completed = {normalize_course_id(c) for c in request.completed}
    options = []
    for cid, secs in lookup_sections(sched, courses).items():
        blocks = [b for s in secs for b in section_blocks(s)]
        warnings = [s["id"] for s in secs if s["schedule_type"] == "unknown"]
        if eligibility(courses[cid], completed)[0] in ("unknown", "ok_llm"):
            warnings.append(cid)
        options.append(Option(cid, tuple(secs), blocks, courses[cid]["credits"], warnings))
    return score_schedule(options, prefs)


# ---------------------------------------------------------------------------
# Run everything

def evaluate(planners=PLANNERS, scenarios=SCENARIOS, top_k=3):
    rows = []
    for sc in scenarios:
        request = PlanningRequest.model_validate(sc["request"])
        courses = get_courses(request.term)
        for name, plan in planners.items():
            start = time.perf_counter()
            out = plan(request, courses, top_k=top_k)
            ms = (time.perf_counter() - start) * 1000
            if ms > 5000:   # only slow planners (the LLM) get a progress line
                print(f"  {sc['name']} / {name}: {ms / 1000:.0f}s", file=sys.stderr, flush=True)

            scheds = out.get("schedules", [])
            problems = [check_schedule(s, request, courses) for s in scheds]
            n_valid = sum(not p for p in problems)
            scores = [penalty(s, request, courses) for s, p in zip(scheds, problems) if not p]
            found = "schedule" if scheds else "none"
            rows.append({
                "scenario": sc["name"], "planner": name,
                "expected": sc["expect"], "got": found,
                # An unreadable LLM answer is never correct, even on a
                # "should fail" case: the model didn't actually say "none".
                "correct_outcome": (found == sc["expect"] and n_valid == len(scheds)
                                    and not out.get("report", {}).get("llm_error")),
                "schedules": len(scheds), "valid": n_valid,
                "best_penalty": min(scores) if scores else None,
                "runtime_ms": round(ms, 1),
                "nodes": out.get("report", {}).get("nodes_explored"),
                "hit_node_limit": out.get("report", {}).get("hit_node_limit", False),
                "llm_error": out.get("report", {}).get("llm_error"),
                "llm_raw": out.get("report", {}).get("llm_raw"),
                "problems": [p for p in problems if p],
                "blocked": out.get("report", {}).get("blocked", {}),
            })
    return rows


def summarize(rows):
    summary = {}
    for name in dict.fromkeys(r["planner"] for r in rows):
        mine = [r for r in rows if r["planner"] == name]
        total = sum(r["schedules"] for r in mine)
        solved = [r for r in mine if r["best_penalty"] is not None]
        summary[name] = {
            "correct_outcomes": f"{sum(r['correct_outcome'] for r in mine)}/{len(mine)}",
            "valid_schedules": f"{sum(r['valid'] for r in mine)}/{total}",
            "avg_best_penalty": round(sum(r["best_penalty"] for r in solved) / len(solved), 2)
                                if solved else None,
            "avg_runtime_ms": round(sum(r["runtime_ms"] for r in mine) / len(mine), 1),
        }
    return summary


def to_markdown(rows, summary):
    def cell(v):
        return "-" if v is None else str(v)
    lines = ["| Scenario | Planner | Expected | Got | Valid | Best penalty | Runtime (ms) | Nodes |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        mark = "" if r["correct_outcome"] else " ✗"
        lines.append(f"| {r['scenario']} | {r['planner']} | {r['expected']} | {r['got']}{mark} "
                     f"| {r['valid']}/{r['schedules']} | {cell(r['best_penalty'])} "
                     f"| {r['runtime_ms']} | {cell(r['nodes'])} |")
    lines += ["", "| Planner | Correct outcomes | Valid schedules | Avg best penalty | Avg runtime (ms) |",
              "| --- | --- | --- | --- | --- |"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['correct_outcomes']} | {s['valid_schedules']} "
                     f"| {cell(s['avg_best_penalty'])} | {s['avg_runtime_ms']} |")
    problems = [(r["scenario"], r["planner"], p) for r in rows for p in r["problems"]]
    if problems:
        lines += ["", "Invalid schedules:"]
        lines += [f"- {sc} / {pl}: {'; '.join(p)}" for sc, pl, p in problems]
    return "\n".join(lines)


def ablation_markdown(rows):
    """One row per scenario, one column per variant: search nodes (runtime)."""
    names = list(dict.fromkeys(r["planner"] for r in rows))
    by = {(r["scenario"], r["planner"]): r for r in rows}
    lines = ["Search nodes explored (runtime ms). * = stopped at the node limit "
             f"({ABLATION_NODE_LIMIT:,}), so the result is best-found, not guaranteed best.", "",
             "| Scenario | " + " | ".join(names) + " |",
             "| --- |" + " --- |" * len(names)]
    for sc in dict.fromkeys(r["scenario"] for r in rows):
        cells = []
        for n in names:
            r = by[(sc, n)]
            star = "*" if r["hit_node_limit"] else ""
            cells.append(f"{r['nodes']:,}{star} ({r['runtime_ms']:,})")
        lines.append(f"| {sc} | " + " | ".join(cells) + " |")

    lines += ["", "| Variant | Total nodes | vs full | Total runtime (ms) | Correct outcomes "
              "| Valid schedules | Avg best penalty | Hit node limit |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    summary = summarize(rows)
    full = sum(r["nodes"] for r in rows if r["planner"] == names[0]) or 1
    for n in names:
        mine = [r for r in rows if r["planner"] == n]
        nodes = sum(r["nodes"] for r in mine)
        s = summary[n]
        lines.append(f"| {n} | {nodes:,} | {nodes / full:.1f}x "
                     f"| {round(sum(r['runtime_ms'] for r in mine), 1):,} "
                     f"| {s['correct_outcomes']} | {s['valid_schedules']} "
                     f"| {'-' if s['avg_best_penalty'] is None else s['avg_best_penalty']} "
                     f"| {sum(r['hit_node_limit'] for r in mine)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="write results/eval_planners.{md,json}")
    ap.add_argument("--source", choices=["supabase", "json"], default="supabase",
                    help="course data to evaluate on (default: supabase, like the app)")
    ap.add_argument("--llm", action="store_true",
                    help="add the LLM-only baseline (needs Ollama running)")
    ap.add_argument("--think", action="store_true",
                    help="let Qwen think before answering (slower), with --llm")
    ap.add_argument("--max-tokens", type=int, default=LLM_MAX_TOKENS,
                    help="how much the LLM may write before it's stopped, with --llm")
    ap.add_argument("--ablation", action="store_true",
                    help="run the CSP ablation study instead of the planner comparison")
    args = ap.parse_args()
    os.environ["COURSE_SOURCE"] = args.source
    LLM_MAX_TOKENS = args.max_tokens

    if args.ablation:
        name = "ablation"
        rows = evaluate(planners=ABLATION_PLANNERS)
        body = ablation_markdown(rows)
        summary = summarize(rows)
    else:
        name = "eval_planners"
        planners = dict(PLANNERS)
        if args.llm:
            label = f"LLM only ({MODEL_NAME}{', thinking' if args.think else ''})"
            planners[label] = lambda req, crs, top_k=3: llm_only_planner(
                req, crs, top_k, think=args.think)
            name = "eval_planners_llm"
        rows = evaluate(planners=planners)
        summary = summarize(rows)
        body = to_markdown(rows, summary)
        errors = [(r["scenario"], r["llm_error"]) for r in rows if r.get("llm_error")]
        if errors:
            body += "\n\nUnreadable LLM output (counted as no schedule):\n"
            body += "\n".join(f"- {sc}: {err}" for sc, err in errors)

    used = sorted(set(scheduler.data_source.values()))
    md = f"Course data: {', '.join(used)}\n\n" + body
    print(md)
    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"{name}.md").write_text(md + "\n")
        (RESULTS_DIR / f"{name}.json").write_text(
            json.dumps({"data_source": used, "summary": summary, "rows": rows}, indent=2) + "\n")
        print(f"\nSaved to {RESULTS_DIR}/{name}.md and .json")
