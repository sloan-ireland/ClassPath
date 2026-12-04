import os

import requests
from pydantic import ValidationError
import re

from app.schemas import PlanningRequest, InterpretedRequest
from app.rag.course_resolver import CourseResolver
from app.rag.retriever import CourseRetriever

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/chat"
)

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3:4b")

INTERPRETATION_PROMPT = """
You interpret university course scheduling requests.

Extract only information provided by the student.
Do not recommend courses or invent information.

COURSE RULES:
- Required courses are specific courses the student must take.
- Optional courses are specific courses the student would prefer
  to take but does not strictly require.
- Completed courses are courses the student says they finished.
- Preserve course IDs and course names as provided by the student.
- Do not attempt to resolve course names into course IDs.
- Do not infer prerequisites or completed courses.

ACADEMIC INTEREST RULES:
- Only extract interests when the student requests related courses,
  not when they request specific course names.
- Convert informal interests into standard academic subjects.
  Do not copy full sentences or descriptions.
- Each entry represents one academic topic to search independently.
- Keep synonyms and closely related search terms together in one string.
- Separate different academic subjects into different strings.
- Do not invent interests or recommend courses.

Examples:

"I need Artificial Intelligence and Natural Language Processing."
required: ["Artificial Intelligence", "Natural Language Processing"]
academic_interests: []

"I want courses about how computers communicate with each other."
required: []
academic_interests: ["computer networking, data communications, network protocols"]

"I want to build intelligent agents that understand human language."
required: []
academic_interests: ["artificial intelligence agents", "natural language processing"]

"I'm interested in networking and machine learning."
required: []
academic_interests: ["networking", "machine learning"]

"I want courses related to image recognition and computer vision."
required: []
academic_interests: ["image recognition, computer vision"]

"I need Artificial Intelligence and want other AI-related courses."
required: ["Artificial Intelligence"]
academic_interests: ["artificial intelligence"]

SCHEDULING RULES:
- Represent semesters using the format YYYY-fall or YYYY-spring.
- The student must explicitly specify both the semester and year.
- If either is missing, return null.
- Relative terms such as "next semester", "this semester",
  or "next fall" must return null.
- Never infer the semester or year.
- Extract credit limits only when explicitly specified.
- Treat minimum and maximum credit limits independently.
- Never copy one credit limit into the other unless the
  student explicitly requests an exact number of credits.
- Never use zero as a default credit limit.
- If either credit limit is unspecified, return null for it.

Credit examples:
"12 to 16 credits":
min_credits: 12
max_credits: 16

"Exactly 15 credits":
min_credits: 15
max_credits: 15

"At least 12 credits":
min_credits: 12
max_credits: null

"At most 15 credits":
min_credits: null
max_credits: 15

"No more than 18 credits":
min_credits: null
max_credits: 18

"No fewer than 12 credits":
min_credits: 12
max_credits: null

No credit requirement specified:
min_credits: null
max_credits: null

- Use day abbreviations: Mon, Tue, Wed, Thu, Fri, Sat, Sun.
- Use 24-hour time in HH:MM format.
- If time preferences are missing, return null.
- If no days should be avoided, return an empty list.

OUTPUT RULES:
- Return only the JSON object matching the provided schema.
- Include every field.
- Do not include explanations or Markdown.
"""


def interpret_request(student_prompt: str) -> InterpretedRequest:
    schema = InterpretedRequest.model_json_schema()
    schema["required"] = list(schema["properties"])

    prefs_schema = schema["$defs"]["SchedulingPreferences"]
    prefs_schema["required"] = list(prefs_schema["properties"])

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": INTERPRETATION_PROMPT,
                },
                {
                    "role": "user",
                    "content": student_prompt,
                },
            ],
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "num_ctx": 8192,
            },
        },
        timeout=120,
    )

    response.raise_for_status()
    response_data = response.json()

    content = response_data["message"]["content"]

    print("\nRequest interpretation:")
    print(content)

    print("\nInterpretation performance:")
    print(f"Model: {response_data.get('model')}")
    print(f"Total time: {response_data['total_duration'] / 1e9:.2f}s")
    print(f"Input tokens: {response_data['prompt_eval_count']}")
    print(f"Output tokens: {response_data['eval_count']}")

    try:
        return InterpretedRequest.model_validate_json(content)

    except ValidationError as error:
        raise ValueError(
            f"LLM produced an invalid request interpretation: {error}"
        ) from error


def extract_constraints(student_prompt: str) -> PlanningRequest:
    request = interpret_request(student_prompt)

    missing = []

    term_match = re.search(
        r"\b(fall|spring)\s+(\d{4})\b",
        student_prompt,
        re.IGNORECASE,
    )

    if term_match:
        semester, year = term_match.groups()
        request.term = f"{year}-{semester.lower()}"
    else:
        request.term = None
        missing.append("the semester and year you want to plan for")

    if request.min_credits is None and request.max_credits is None:
        missing.append("your desired credit range")
    elif request.min_credits is None:
        missing.append("your minimum number of credits")
    elif request.max_credits is None:
        missing.append("your maximum number of credits")

    if missing:
        raise ValueError(
            "Please specify " + " and ".join(missing) + "."
        )

    resolver = CourseResolver()

    if not any(term == request.term for _, term in resolver.course_terms):
        raise ValueError(
            f"No course catalog is available for {request.term}. "
            "Please select another semester."
        )

    required = [
        resolver.resolve(course) for course in request.required
    ]

    optional = [
        resolver.resolve(course) for course in request.optional
    ]

    completed = [
        resolver.resolve(course) for course in request.completed
    ]

    for course_id in required + optional:
        if not resolver.is_offered(course_id, request.term):
            raise ValueError(
                f"Course {course_id} is not offered in {request.term}. "
                "Please select another course or semester."
            )

    for course_id in required:
        if course_id in completed:
            raise ValueError(
                f"You requested {course_id}, but also indicated "
                "that you have already completed it. "
                "Please clarify whether you want to retake it."
            )

    if request.academic_interests:
        retriever = CourseRetriever()

        for query in request.academic_interests:
            results = retriever.search(
                query,
                top_k=10,
                term=request.term,
            )

            threshold = min(
                0.64,
                max(
                    (result["score"] for result in results),
                    default=0.0,
                ) * 0.90,
            )

            print(f"\nSemantic retrieval: {query}")
            print(f"Threshold: {threshold:.4f}")

            for result in results:
                course = result["course"]
                course_id = course["course_id"]
                score = result["score"]

                print(
                    f"{course_id} | {course['title']} | "
                    f"Score: {score:.4f} | "
                    f"{'Accepted' if score >= threshold else 'Rejected'}"
                )

                if score < threshold:
                    continue

                try:
                    course_id = resolver.resolve(course_id)
                except ValueError:
                    continue

                if resolver.is_offered(course_id, request.term):
                    optional.append(course_id)

    required = list(dict.fromkeys(required))
    completed = list(dict.fromkeys(completed))

    optional = list(dict.fromkeys(
        course_id
        for course_id in optional
        if course_id not in required
        and course_id not in completed
    ))

    return PlanningRequest(
        term=request.term,
        required=required,
        optional=optional,
        completed=completed,
        min_credits=request.min_credits,
        max_credits=request.max_credits,
        prefs=request.prefs,
    )


if __name__ == "__main__":
    prompt = (
        "For Fall 2026, I need CSCI 235 and would prefer "
        "Natural Language Processing. "
        "I also want courses related to artificial intelligence. "
        "I've completed CSCI 135 and CSCI 150. "
        "I want 12 to 16 credits and no Fridays."
    )

    result = extract_constraints(prompt)
    print("\nFinal PlanningRequest:")
    print(result.model_dump_json(indent=2))