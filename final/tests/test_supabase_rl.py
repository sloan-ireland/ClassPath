from copy import deepcopy
import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from app.planning import PlanningInput
from app.rl.environment import SchedulingEnv
from app.rl_data import CourseDataStore
from app.supabase_catalog import CLASSPATH_URL, ClassPathCatalogReader, ClassPathConfig

DATA = Path(__file__).resolve().parents[1] / "data" / "scoped"
TERM = "2027-spring"


def raw_tables():
    tables = {name: json.loads((DATA / TERM / (name + ".json")).read_text())
              for name in ("terms", "courses", "sections", "meetings")}
    for row in tables["courses"]:
        row.pop("required_components", None)
    for row in tables["sections"]:
        row.pop("type", None)
    return tables


class Database:
    def __init__(self, tables, cap=2):
        self.tables, self.cap, self.requests = tables, cap, []

    def open(self, request, timeout):
        self.requests.append(request)
        assert request.get_method() == "GET"
        assert urlsplit(request.full_url).netloc == "kxjppqyawhfjclbidtwc.supabase.co"
        table = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        query = parse_qs(urlsplit(request.full_url).query)
        rows = deepcopy(self.tables[table])
        for key, values in query.items():
            expr = values[0]
            if expr.startswith("eq."):
                rows = [row for row in rows if row.get(key) == expr[3:]]
            elif expr.startswith("in.("):
                ids = expr[4:-1].split(",")
                rows = [row for row in rows if row.get(key) in ids]
        rows.sort(key=lambda row: tuple(row[k] for k in query["order"][0].split(",")))
        start = int(query["offset"][0])
        batch = rows[start:start + min(int(query["limit"][0]), self.cap)]
        response = io.BytesIO(json.dumps(batch).encode())
        span = f"{start}-{start + len(batch) - 1}" if batch else "*"
        response.headers = {"Content-Range": f"{span}/{len(rows)}"}
        response.geturl = lambda: request.full_url
        return response


def reader(database):
    return ClassPathCatalogReader(ClassPathConfig("offline-test-key"),
                                 data_dir=DATA, opener=database.open, page_size=500)


def test_live_shape_matches_offline_and_paginate_server_caps():
    db = Database(raw_tables())
    catalog, report = reader(db).load_catalog(TERM, ["MATH 155"])
    reference = CourseDataStore(DATA).catalog(TERM)["MATH 15500"]
    for key in ("credits", "prerequisites", "corequisites", "required_components"):
        assert catalog["MATH 15500"][key] == reference[key]
    for actual, expected in zip(catalog["MATH 15500"]["sections"], reference["sections"]):
        for key in ("id", "meetings", "type", "prerequisites", "schedule_type"):
            assert actual.get(key) == expected.get(key)
    assert report["counts"]["sections"] == 7
    assert report["changed_rules"] == []
    assert len(report["pages"]) > 4
    assert all("term_id=eq." in request.full_url for request in db.requests
               if "/meetings?" not in request.full_url)
    env = SchedulingEnv(catalog, PlanningInput(TERM, required=("MATH 15500",),
                        completed=frozenset(["MATH 15000"]), min_credits=4, max_credits=4))
    assert sum(env.action_mask()[:-1]) == 6


@pytest.mark.parametrize("field", ["prerequisites", "corequisites", "pre_or_corequisites"])
def test_changed_rule_stays_unknown_and_blocks(field):
    tables = raw_tables()
    next(row for row in tables["courses"] if row["course_id"] == "MATH 15500")[field] = "MATH 99900"
    catalog, report = reader(Database(tables)).load_catalog(TERM, ["MATH 15500"])
    assert report["changed_rules"] == [{"course_id": "MATH 15500", "field": field}]
    env = SchedulingEnv(catalog, PlanningInput(TERM, required=("MATH 15500",),
                        completed=frozenset(["MATH 15000"]), min_credits=4, max_credits=4))
    assert not any(env.action_mask()[:-1])


def test_unknown_meeting_and_changed_section_override_remain_blocked():
    tables = raw_tables()
    row = next(row for row in tables["sections"] if row["section_id"] == "HTR01-1272-1966")
    row["dependency_overrides"] = {"prerequisites": "MATH 99900"}
    for meeting in tables["meetings"]:
        if meeting["section_id"] == "HTR01-1272-1967":
            meeting["start_time"] = None
    catalog, _ = reader(Database(tables)).load_catalog(TERM, ["MATH 15500"])
    env = SchedulingEnv(catalog, PlanningInput(TERM, required=("MATH 15500",),
                        completed=frozenset(["MATH 15000"]), min_credits=4, max_credits=4))
    assert sum(env.action_mask()[:-1]) == 4


def test_wrong_project_and_unsupported_courses_fail_before_requests():
    with pytest.raises(ValueError, match="Only the ClassPath"):
        ClassPathConfig("key", "https://other.example")
    assert "offline-test-key" not in repr(ClassPathConfig("offline-test-key"))
    db = Database(raw_tables())
    with pytest.raises(ValueError, match="outside"):
        reader(db).load_catalog(TERM, ["MATH 99900"])
    assert not db.requests
