from copy import deepcopy
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import api, comparison
from app.planning import PlanningInput
from app.rl_data import CourseDataStore
from app.schemas import PlanningRequest


def test_comparison_uses_shared_rows_and_independent_policy(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    term = "2026-fall"
    data = root / "final" / "data" / "scoped"
    ids = ["CSCI 23500", "CSCI 26000"]
    approved = CourseDataStore(data).catalog(term)
    catalog = {cid: approved[cid] for cid in ids}
    raw = {name: json.loads((data / term / (name + ".json")).read_text())
           for name in ("courses", "sections", "meetings", "terms")}
    raw["courses"] = [row for row in raw["courses"] if row["course_id"] in ids]
    raw["sections"] = [row for row in raw["sections"] if row["course_id"] in ids]
    section_ids = {row["section_id"] for row in raw["sections"]}
    raw["meetings"] = [row for row in raw["meetings"] if row["section_id"] in section_ids]

    class Reader:
        def load_catalog(self, received_term, courses, *, include_raw):
            assert received_term == term and set(courses) == set(ids) and include_raw
            return deepcopy(catalog), {"data_source": "fixture"}, deepcopy(raw)

    request = PlanningRequest(term=term, required=ids,
        completed=["CSCI 12700", "CSCI 13500", "CSCI 15000", "CSCI 16000", "MATH 15000"],
        min_credits=6, max_credits=6)
    result = comparison.compare_planners(request, reader=Reader())
    assert result["csp"]["schedules"] and result["rl"]["schedules"]
    for planner in ("csp", "rl"):
        evaluation = result[planner]["schedules"][0]["evaluation"]
        assert evaluation["validation"]["status"] in ("valid", "indeterminate")
        assert evaluation["preference_penalty"] is not None

    calls = []
    monkeypatch.setattr(api, "prepare_comparison_catalog", lambda: None)
    monkeypatch.setattr(api, "extract_constraints", lambda message: calls.append(message) or request)
    monkeypatch.setattr(api, "compare_planners", lambda value: result)
    response = TestClient(api.app).post("/compare", json={"message": "My request"})
    assert response.status_code == 200
    assert calls == ["My request"]
    assert response.json()["constraints"]["required"] == ids
