"""Save the structured prerequisite checklists from course_data/*.json.

Supabase stores prerequisites as text only, so the 60 all/any checklists that
came with the original course data would be lost. This writes them to
course_data/parsed/prereqs_verified.json, which app/course_source.py attaches
to the Supabase data (only when they still match Supabase's text).

  python3 -m scripts.export_verified_prereqs
"""

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "course_data" / "parsed" / "prereqs_verified.json"


def export():
    out = {}
    for path in sorted(glob.glob(str(ROOT / "course_data" / "*.json"))):
        data = json.loads(Path(path).read_text())
        for course in data["courses"]:
            prereq = course.get("prerequisites")
            if not prereq or not ("all" in prereq or "any" in prereq):
                continue
            tree = {k: v for k, v in prereq.items() if k != "text"}
            out.setdefault(data["term"], {})[course["course_id"]] = {
                "text": prereq.get("text"), "tree": tree}
    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


if __name__ == "__main__":
    saved = export()
    print(f"Saved {sum(len(v) for v in saved.values())} checklists to {OUT_PATH}")
