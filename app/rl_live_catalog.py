from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app.planning import DATA_DIR, normalize_course_id
from app.rl_data import CourseDataStore, normalize_catalog

CLASSPATH_URL = "https://kxjppqyawhfjclbidtwc.supabase.co"
RULE_FIELDS = ("prerequisites", "corequisites", "pre_or_corequisites")
COMPONENTS = {"LEC": "lecture", "REC": "recitation", "LAB": "laboratory",
              "SEM": "seminar", "IND": "independent_study", "RSC": "research", "INT": "internship"}


@dataclass(frozen=True)
class ClassPathConfig:
    api_key: str = field(repr=False)
    url: str = CLASSPATH_URL

    def __post_init__(self):
        if self.url.rstrip("/") != CLASSPATH_URL:
            raise ValueError("Only the ClassPath Supabase project is supported.")
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("Set CLASSPATH_SUPABASE_KEY in the local environment or --env-file.")

    @classmethod
    def from_env(cls, env_file=None):
        values = {}
        if env_file is not None:
            for line in Path(env_file).read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.strip().removeprefix("export ").partition("=")
                if sep and key.strip() in {"CLASSPATH_SUPABASE_URL", "CLASSPATH_SUPABASE_KEY"}:
                    values[key.strip()] = value.strip().strip("\"'")
        values.update(os.environ)
        return cls(values.get("CLASSPATH_SUPABASE_KEY", ""),
                   values.get("CLASSPATH_SUPABASE_URL", CLASSPATH_URL))


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ClassPathCatalogReader:
    ORDERS = {"terms": "term_id", "courses": "term_id,course_id",
              "sections": "section_id", "meetings": "section_id,meeting_index"}

    def __init__(self, config, *, data_dir=DATA_DIR, page_size=500, opener=None):
        if not isinstance(config, ClassPathConfig):
            raise TypeError("Use a validated ClassPathConfig.")
        if type(page_size) is not int or not 1 <= page_size <= 1000:
            raise ValueError("Invalid page size.")
        self.config = config
        self.data_dir = Path(data_dir)
        self.page_size = page_size
        self.open = opener or build_opener(_NoRedirects()).open
        self.pages = []

    def _rows(self, table, filters):
        params = {"select": "*", "order": self.ORDERS[table], **filters}
        result, total = [], None
        while True:
            params.update(limit=self.page_size, offset=len(result))
            url = CLASSPATH_URL + "/rest/v1/" + table + "?" + urlencode(params)
            headers = {"apikey": self.config.api_key, "Accept-Profile": "public",
                       "Accept": "application/json", "Prefer": "count=exact"}
            if self.config.api_key.startswith("eyJ"):
                headers["Authorization"] = "Bearer " + self.config.api_key
            try:
                with self.open(Request(url, headers=headers, method="GET"), timeout=30) as response:
                    if response.geturl() != url:
                        raise ValueError("ClassPath redirect rejected.")
                    raw = response.read(32 * 1024 * 1024 + 1)
                    if len(raw) > 32 * 1024 * 1024:
                        raise ValueError("ClassPath response size limit exceeded.")
                    batch = json.loads(raw)
                    content_range = response.headers.get("Content-Range", "")
            except HTTPError as error:
                raise RuntimeError(f"ClassPath {table} read failed (HTTP {error.code}).") from None
            except (URLError, TimeoutError, OSError):
                raise RuntimeError(f"ClassPath {table} connection failed.") from None
            match = re.fullmatch(r"(\d+-\d+|\*)/(\d+)", content_range)
            if not match or not isinstance(batch, list) or any(not isinstance(row, dict) for row in batch):
                raise ValueError("ClassPath returned an unverifiable page.")
            count = int(match[2])
            if total is not None and total != count:
                raise ValueError("ClassPath row count changed during retrieval. Retry the request.")
            total = count
            if (batch and match[1] != f"{len(result)}-{len(result) + len(batch) - 1}"
                    or not batch and len(result) != total):
                raise ValueError("ClassPath returned an incomplete page.")
            self.pages.append({"table": table, "offset": len(result), "rows": len(batch), "total": total})
            result.extend(batch)
            if len(result) == total:
                return result
            if len(result) > total or total > 100000:
                raise ValueError("ClassPath pagination count exceeded.")

    def _fetch_in(self, table, column, ids, filters):
        result = []
        for start in range(0, len(ids), 50):
            chunk = ids[start:start + 50]
            result.extend(self._rows(table, {**filters, column: "in.(" + ",".join(chunk) + ")"}))
        return result

    def load_catalog(self, term, course_ids, *, include_raw=False):
        self.pages = []
        store = CourseDataStore(self.data_dir)
        approved = store.catalog(term)
        wanted = sorted({normalize_course_id(cid) for cid in course_ids})
        if set(wanted) - set(approved):
            raise ValueError("Requested courses are outside the supported RL catalog: " +
                             ", ".join(sorted(set(wanted) - set(approved))))
        tables = {"terms": self._rows("terms", {"term_id": "eq." + term})}
        for table in ("courses", "sections"):
            tables[table] = self._fetch_in(table, "course_id", wanted, {"term_id": "eq." + term})
        section_ids = sorted({s["section_id"] for s in tables["sections"]})
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", sid) for sid in section_ids):
            raise ValueError("Malformed ClassPath section ID.")
        tables["meetings"] = self._fetch_in("meetings", "section_id", section_ids, {})
        raw_fingerprint = hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest()
        raw_tables = deepcopy(tables) if include_raw else None
        for section in tables["sections"]:
            section["type"] = COMPONENTS.get(section.get("section_name", "").rsplit("-", 1)[-1])
        rules, changes = [], []
        for row in tables["courses"]:
            cid = normalize_course_id(row["course_id"])
            reference = approved[cid]["source_evidence"]
            rule = deepcopy(reference["structured"])
            for name in RULE_FIELDS:
                old = reference["course"]
                current = row.get(name)
                prior = old.get(name)
                if isinstance(current, str) and isinstance(prior, str):
                    current, prior = " ".join(current.split()), " ".join(prior.split())
                if (name in row) != (name in old) or current != prior:
                    rule[name] = None
                    changes.append({"course_id": cid, "field": name})
                    # Null corequisites explicitly mean no requirement.
                    if name == "corequisites" and current is not None:
                        rule[name] = {"all": [None]}
                    if name == "corequisites" and name not in row:
                        rule.pop(name)
            observed = {s["type"] for s in tables["sections"] if s["course_id"] == row["course_id"]}
            expected = approved[cid].get("required_components")
            row["required_components"] = deepcopy(expected) if observed == set(expected or []) else None
            rules.append(rule)
        catalog = normalize_catalog(term, tables, rules)
        for change in changes:
            if change["field"] == "pre_or_corequisites":
                catalog[change["course_id"]]["pre_or_corequisites"] = None
        for row in tables["courses"]:
            extra = {key: row[key] for key in ("registration_restrictions", "cohort_restrictions",
                                              "allowed_section_combinations") if row.get(key)}
            if extra:
                catalog[normalize_course_id(row["course_id"])]["restrictions"] = extra
        report = {"data_source": "supabase", "project": "kxjppqyawhfjclbidtwc",
                  "retrieved_at": datetime.now(timezone.utc).isoformat(),
                  "counts": {key: len(value) for key, value in tables.items()},
                  "pages": self.pages, "raw_fingerprint": raw_fingerprint, "changed_rules": changes,
                  "missing_courses": sorted(set(wanted) - set(catalog))}
        return (catalog, report, raw_tables) if include_raw else (catalog, report)
