import json

import httpx
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        CLASSPATH_URL: str = Field(default="http://127.0.0.1:8000/compare")
        TIMEOUT_SECONDS: float = Field(default=300, gt=0)

    def __init__(self):
        self.valves = self.Valves()

    async def pipe(self, body: dict) -> str:
        message = next((item.get("content") for item in reversed(body.get("messages", []))
                        if item.get("role") == "user" and isinstance(item.get("content"), str)), None)
        if not message or not message.strip():
            return "Enter a scheduling request to compare CSP and RL."

        try:
            async with httpx.AsyncClient(timeout=self.valves.TIMEOUT_SECONDS) as client:
                response = await client.post(self.valves.CLASSPATH_URL, json={"message": message})
                response.raise_for_status()
                result = response.json()
        except httpx.HTTPStatusError as error:
            return f"ClassPath returned HTTP {error.response.status_code}: {error.response.text[:1000]}"
        except httpx.TimeoutException:
            return "ClassPath timed out. The local language model may still be processing the request."
        except (httpx.RequestError, ValueError) as error:
            return f"Could not retrieve a ClassPath comparison: {error}"

        def display(planner):
            schedules = planner.get("schedules") or []
            if not schedules:
                return "No schedule returned"
            schedule = schedules[0]
            rows = schedule.get("sections") or schedule.get("selections") or []
            entries = []
            for row in rows:
                course = row.get("course_id", row.get("course", "Unknown course"))
                sections = row.get("section_ids", row.get("section", []))
                if not isinstance(sections, list):
                    sections = [sections]
                entries.append(f"{course}: {', '.join(str(section) for section in sections)}")
            evaluation = schedule.get("evaluation") or {}
            validation = evaluation.get("validation") or {}
            entries.append(f"Validation: {validation.get('status', 'not reported')}")
            penalty = evaluation.get("preference_penalty")
            entries.append(f"Preference penalty: {penalty if penalty is not None else 'unknown'}")
            return "<br>".join(str(entry).replace("|", "\\|") for entry in entries)

        csp = result.get("csp") or {}
        rl = result.get("rl") or {}
        timing = result.get("timing_seconds") or {}

        def calendar(name, planner):
            schedules = planner.get("schedules") or []
            if not schedules:
                return f"### {name} weekly schedule\n\nNo schedule returned."
            details = schedules[0].get("meeting_details")
            if details is None:
                return f"### {name} weekly schedule\n\nMeeting details not supplied by the server."
            days = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
            cells = {}
            unplaced = []
            for section in details:
                label = f"{section['course_id']} ({section['section_id']})"
                meetings = section.get("meetings") or []
                kind = section.get("schedule_type")
                if kind == "asynchronous":
                    unplaced.append(f"{label}: asynchronous")
                    continue
                if not meetings:
                    unplaced.append(f"{label}: meeting time unknown")
                for meeting in meetings:
                    start, end = meeting.get("start"), meeting.get("end")
                    meeting_days = meeting.get("days") or []
                    if not start or not end or not meeting_days or any(day not in days for day in meeting_days):
                        unplaced.append(f"{label}: meeting time or day unknown")
                        continue
                    interval = (start, end)
                    for day in meeting_days:
                        cells.setdefault(interval, {}).setdefault(day, []).append(label)
            lines = [f"### {name} weekly schedule", "", "| Time | " + " | ".join(days) + " |",
                     "| --- | " + " | ".join(["---"] * len(days)) + " |"]
            for start, end in sorted(cells):
                row = ["<br>".join(cells[(start, end)].get(day, [])) for day in days]
                lines.append(f"| {start}–{end} | " + " | ".join(row) + " |")
            if not cells:
                lines.append("| No scheduled meeting times | " + " | ".join([""] * len(days)) + " |")
            if unplaced:
                lines.extend(["", "**Not placed on calendar:** " + "; ".join(unplaced)])
            return "\n".join(lines)

        rl_report = dict(rl.get("report") or {})
        rl_report["outcomes"] = [{key: value for key, value in outcome.items() if key != "masked_reasons"}
                                 for outcome in rl_report.get("outcomes", [])]
        reports = json.dumps({"csp": csp.get("report"), "rl": rl_report}, indent=2, default=str)
        return ("## ClassPath comparison\n\n"
                f"| CSP | RL |\n| --- | --- |\n| {display(csp)} | {display(rl)} |\n\n"
                f"{calendar('CSP', csp)}\n\n{calendar('RL', rl)}\n\n"
                f"Timing in seconds: CSP {timing.get('csp', 'unknown')}, "
                f"RL {timing.get('rl', 'unknown')}, data retrieval {timing.get('retrieval', 'unknown')}.\n\n"
                "Validation may be provisional; see the reports below for warnings and limitations.\n\n"
                f"<details><summary>Planner reports</summary>\n\n```json\n{reports}\n```\n</details>")
