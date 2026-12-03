"""Supabase rows -> solver shape, and option A checklists. No network needed:
Supabase is replaced by a fake client serving hand-written rows."""

import app.course_source as cs
from csp_solver import eligibility, solve

TERM = "2026-fall"

COURSES = [
    {"term_id": TERM, "course_id": "CSCI 13500", "credits_min": "4.00", "credits_max": "4.00",
     "prerequisites": "CSCI 12700 and MATH 12500.", "corequisites": None},
    {"term_id": TERM, "course_id": "CSCI 22700", "credits_min": 3, "credits_max": 3,
     "prerequisites": None, "corequisites": None},
    {"term_id": "2027-spring", "course_id": "CSCI 13500", "credits_min": 4, "credits_max": 4,
     "prerequisites": None, "corequisites": None},
]
SECTIONS = [
    {"section_id": "HTR01-1269-6013", "term_id": TERM, "course_id": "CSCI 13500", "section_name": "01-LEC"},
    {"section_id": "HTR01-1269-5586", "term_id": TERM, "course_id": "CSCI 13500", "section_name": "1R08-REC"},
    {"section_id": "HTR01-1269-5587", "term_id": TERM, "course_id": "CSCI 13500", "section_name": "1R07-REC"},
    {"section_id": "HTR01-1269-7000", "term_id": TERM, "course_id": "CSCI 22700", "section_name": "01-LEC"},
]
MEETINGS = [
    {"section_id": "HTR01-1269-6013", "meeting_index": 0, "days": ["Mon", "Wed"],
     "start_time": "10:00:00", "end_time": "11:15:00", "schedule_type": "scheduled"},
    {"section_id": "HTR01-1269-5586", "meeting_index": 0, "days": ["Fri"],
     "start_time": "14:00:00", "end_time": "15:50:00", "schedule_type": "scheduled"},
    {"section_id": "HTR01-1269-5587", "meeting_index": 0, "days": [],
     "start_time": None, "end_time": None, "schedule_type": "unknown"},
    {"section_id": "HTR01-1269-7000", "meeting_index": 0, "days": [],
     "start_time": None, "end_time": None, "schedule_type": "asynchronous"},
]


def built():
    return cs.build_courses(TERM, COURSES, SECTIONS, MEETINGS)


def test_rows_become_solver_shape():
    c = built()
    assert set(c) == {"CSCI 13500", "CSCI 22700"}          # other term left out
    sad = c["CSCI 13500"]
    assert sad["credits"] == 4
    assert sad["required_components"] == ["lecture", "recitation"]
    lec = next(s for s in sad["sections"] if s["id"] == "6013")
    assert lec == {"id": "6013", "type": "lecture", "schedule_type": "scheduled",
                   "meetings": [{"days": ["Mon", "Wed"], "start": "10:00", "end": "11:15"}]}
    rec_unknown = next(s for s in sad["sections"] if s["id"] == "5587")
    assert rec_unknown["schedule_type"] == "unknown"
    assert rec_unknown["meetings"] == [{"days": [], "start": None, "end": None}]
    assert c["CSCI 22700"]["sections"][0]["schedule_type"] == "asynchronous"
    assert sad["prerequisites"] == {"text": "CSCI 12700 and MATH 12500."}


def test_solver_runs_on_supabase_shape():
    results, report = solve(built(), required=["CSCI 13500", "CSCI 22700"],
                            completed=["CSCI 12700", "MATH 12500"],
                            min_credits=0, max_credits=18)
    assert results and results[0]["credits"] == 7
    # the unknown-time recitation is never picked
    assert all(e["section"] != "5587" for e in results[0]["sections"])


def test_verified_checklist_attached_when_text_matches():
    c = built()
    verified = {"CSCI 13500": {"text": "older wording", "tree": {"all": ["CSCI 12700", "MATH 12500"]}}}
    skipped = cs.attach_saved_prereqs(c, TERM, verified=verified, llm={})
    assert skipped == {}
    assert eligibility(c["CSCI 13500"], {"CSCI 12700"})[0] == "blocked"
    assert eligibility(c["CSCI 13500"], {"CSCI 12700", "MATH 12500"})[0] == "ok"


def test_checklist_rejected_when_rule_changed():
    c = built()
    verified = {"CSCI 13500": {"text": "CSCI 12700.", "tree": {"all": ["CSCI 12700"]}}}
    skipped = cs.attach_saved_prereqs(c, TERM, verified=verified, llm={})
    assert "CSCI 13500" in skipped
    assert eligibility(c["CSCI 13500"], set())[0] == "unknown"   # warned, not blocked


def test_restrictions_dont_count_as_rule_courses():
    c = built()
    c["CSCI 13500"]["prerequisites"] = {
        "text": "CSCI 12700. Not open to students who have taken CSCI 23500."}
    verified = {"CSCI 13500": {"text": "CSCI 12700.", "tree": {"all": ["CSCI 12700"]}}}
    assert cs.attach_saved_prereqs(c, TERM, verified=verified, llm={}) == {}


def test_missing_text_uses_saved_checklist_with_note():
    c = built()
    verified = {"CSCI 22700": {"text": "Prereq: CSCI 12700", "tree": {"all": ["CSCI 12700"]}}}
    cs.attach_saved_prereqs(c, TERM, verified=verified, llm={})
    assert eligibility(c["CSCI 22700"], set())[0] == "blocked"
    assert "no prereq text" in c["CSCI 22700"]["prereq_note"]


def test_llm_checklist_attached_with_warning():
    c = built()
    llm = {"CSCI 13500": {"status": "ok", "text": "CSCI 12700 and MATH 12500.",
                          "tree": {"all": ["CSCI 12700", "MATH 12500"]}, "conditions": []}}
    cs.attach_saved_prereqs(c, TERM, verified={}, llm=llm)
    assert eligibility(c["CSCI 13500"], {"CSCI 12700", "MATH 12500"})[0] == "ok_llm"


class FakeQuery:
    def __init__(self, rows):
        self.rows, self.lo, self.hi = list(rows), None, None
    def select(self, *_): return self
    def eq(self, key, value):
        self.rows = [r for r in self.rows if r[key] == value]; return self
    def in_(self, key, values):
        self.rows = [r for r in self.rows if r[key] in set(values)]; return self
    def order(self, key):
        self.rows.sort(key=lambda r: r[key]); return self
    def range(self, lo, hi):
        self.lo, self.hi = lo, hi; return self
    def execute(self):
        data = self.rows if self.lo is None else self.rows[self.lo:self.hi + 1]
        return type("Response", (), {"data": data})()


class FakeClient:
    tables = {"courses": COURSES, "sections": SECTIONS, "meetings": MEETINGS,
              "terms": [{"term_id": TERM}, {"term_id": "2027-spring"}]}
    def table(self, name): return FakeQuery(self.tables[name])


def test_load_from_supabase_pages_through_rows(monkeypatch):
    monkeypatch.setattr(cs, "PAGE_SIZE", 2)
    courses = cs.load_from_supabase(TERM, client=FakeClient())
    assert len(courses["CSCI 13500"]["sections"]) == 3    # needed 2 pages
    assert cs.terms_in_supabase(client=FakeClient()) == {TERM, "2027-spring"}



def test_load_only_requested_courses(monkeypatch):
    monkeypatch.setattr(cs, "IN_CHUNK", 1)                 # forces several .in_() chunks
    courses = cs.load_from_supabase(TERM, course_ids={"csci 227"}, client=FakeClient())
    assert set(courses) == {"CSCI 22700"}                  # CSCI 13500 not fetched
    assert [s["id"] for s in courses["CSCI 22700"]["sections"]] == ["7000"]


def test_meetings_fetched_only_for_wanted_sections():
    asked = []

    class SpyQuery(FakeQuery):
        def in_(self, key, values):
            asked.append((key, sorted(values))); return super().in_(key, values)

    class SpyClient(FakeClient):
        def table(self, name): return SpyQuery(self.tables[name])

    cs.load_from_supabase(TERM, course_ids=["CSCI 22700"], client=SpyClient())
    assert ("section_id", ["HTR01-1269-7000"]) in asked
