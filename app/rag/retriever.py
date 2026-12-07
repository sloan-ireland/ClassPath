
import json
import os
import re
from pathlib import Path

import numpy as np
import requests

INDEX_PATH = Path(__file__).resolve().parent / "course_embeddings.json"

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/chat",
).replace("/api/chat", "/api/embed")


class CourseRetriever:
    def __init__(self):
        with open(INDEX_PATH, "r", encoding="utf-8") as file:
            index = json.load(file)

        self.courses = index["courses"]
        self.embeddings = np.array(index["embeddings"], dtype=float)
        self.embedding_model = index["model"]

    def embed_query(self, query: str):
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": self.embedding_model,
                "input": f"search_query: {query}",
            },
            timeout=120,
        )

        response.raise_for_status()

        return np.array(
            response.json()["embeddings"][0],
            dtype=float,
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        term: str | None = None,
    ):
        # Find explicitly mentioned course IDs.
        matches = re.findall(
            r"\b([A-Za-z]{2,5})\s*-?\s*(\d{3,5})\b",
            query,
        )

        exact_results = []
        seen = set()

        for subject, number in matches:
            if len(number) == 3:
                number += "00"

            course_id = f"{subject.upper()} {number}"

            for course in self.courses:
                if course["course_id"].upper() == course_id:
                    key = (course["course_id"], course["term"])

                    if key not in seen:
                        exact_results.append({
                            "course": course,
                            "score": 1.0,
                            "context": json.dumps(course),
                        })
                        seen.add(key)

        # Identify courses eligible for semantic retrieval.
        eligible_indices = [
            i
            for i, course in enumerate(self.courses)
            if (term is None or course["term"] == term)
            and (course["course_id"], course["term"]) not in seen
        ]

        if not eligible_indices or top_k <= 0:
            return exact_results

        # Generate an embedding for the student's question.
        query_embedding = self.embed_query(query)

        # Select embeddings belonging to eligible courses.
        eligible_embeddings = self.embeddings[eligible_indices]

        # Compute cosine similarity.
        dot_products = eligible_embeddings @ query_embedding

        course_norms = np.linalg.norm(
            eligible_embeddings,
            axis=1,
        )

        query_norm = np.linalg.norm(query_embedding)

        scores = dot_products / (
            course_norms * query_norm + 1e-10
        )

        # Rank eligible courses by similarity.
        top_indices = np.argsort(scores)[::-1]

        semantic_results = []

        for i in top_indices:
            course = self.courses[eligible_indices[i]]
            key = (course["course_id"], course["term"])

            if key in seen:
                continue

            semantic_results.append({
                "course": course,
                "score": float(scores[i]),
                "context": json.dumps(course),
            })

            seen.add(key)

            if len(semantic_results) >= top_k:
                break

        return exact_results + semantic_results


if __name__ == "__main__":
    retriever = CourseRetriever()

    results = retriever.search(
        "Which courses teach artificial intelligence?",
        top_k=5,
    )

    for result in results:
        course = result["course"]

        print(
            f"{course['course_id']} | "
            f"{course['title']} | "
            f"Similarity: {result['score']:.3f}"
        )
