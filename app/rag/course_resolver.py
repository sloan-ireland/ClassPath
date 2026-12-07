import json
import re
from pathlib import Path

from app.rag.course_loader import load_courses

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "course_data"


def _load_courses_from_json() -> list[dict]:
    courses = []

    for path in DATA_DIR.glob("*.json"):
        data = json.loads(path.read_text())

        for course in data["courses"]:
            courses.append({
                **course,
                "term": data["term"],
            })

    return courses


class CourseResolver:
    def __init__(self):
        try:
            courses = load_courses()
        except Exception as error:
            print(
                f"Supabase unavailable ({error}); "
                "using course_data/*.json"
            )
            courses = _load_courses_from_json()

        self.course_ids = {
            course["course_id"].upper()
            for course in courses
        }

        self.course_terms = {
            (course["course_id"].upper(), course["term"])
            for course in courses
        }

        # Map normalized course titles to course IDs.
        self.course_titles = {}

        for course in courses:
            title = " ".join((course.get("title") or "").upper().split())
            if not title:
                continue
            course_id = course["course_id"].upper()

            self.course_titles.setdefault(title, set()).add(course_id)

    def resolve(self, course_id: str) -> str:
        original = course_id
        course_id = " ".join(course_id.upper().split())

        # Exact course ID match.
        if course_id in self.course_ids:
            return course_id

        # Normalize abbreviated and differently formatted IDs.
        match = re.fullmatch(
            r"([A-Z]{2,5})\s*-?\s*(\d{3,5})",
            course_id,
        )

        if match:
            subject, number = match.groups()

            if len(number) == 3:
                number += "00"

            full_id = f"{subject} {number}"

            if full_id in self.course_ids:
                return full_id

            raise ValueError(
                f"Course {original} could not be found in our course catalog. "
                "Please verify the course ID or provide the course name."
            )

        # Exact course title match.
        matches = self.course_titles.get(course_id, set())

        if len(matches) == 1:
            return next(iter(matches))

        # Multiple courses share the same title.
        if len(matches) > 1:
            candidates = ", ".join(sorted(matches))

            raise ValueError(
                f"Multiple courses match '{original}': {candidates}. "
                "Please specify the course ID."
            )

        raise ValueError(
            f"Course '{original}' could not be found in our course catalog. "
            "Please verify the course name or provide the course ID."
        )

    def is_offered(self, course_id: str, term: str) -> bool:
        course_id = self.resolve(course_id)

        return (course_id, term) in self.course_terms