"""Dataset loading, deterministic fixtures, and transparent lexical graders."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import unicodedata


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    prompt: str
    required: list[str]
    forbidden: list[str]
    baseline: str
    regressed: str


def load_cases(path: str | Path | None = None) -> list[Case]:
    source = Path(path) if path else Path(__file__).resolve().with_name("cases.json")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Dataset must be a nonempty list")
    cases = []
    ids = set()
    for item in raw:
        if not isinstance(item, dict) or set(item) != set(Case.__annotations__):
            raise ValueError("Each case must contain exactly the documented fields")
        for field in ("id", "category", "prompt", "baseline", "regressed"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(f"Case field {field} must be a nonempty string")
        for field in ("required", "forbidden"):
            if not isinstance(item[field], list) or any(
                not isinstance(term, str) or not term.strip() for term in item[field]
            ):
                raise ValueError(f"{field} must be a list of nonempty strings")
        if not item["required"] and not item["forbidden"]:
            raise ValueError("Every case needs at least one grading rule")
        if item["id"] in ids:
            raise ValueError(f"Duplicate case id: {item['id']}")
        ids.add(item["id"])
        cases.append(Case(**item))
    return cases


def normalize(text: str) -> str:
    """Normalize Unicode, case, and all whitespace before comparisons."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def grade(case: Case, response: str) -> dict:
    normalized = normalize(response)
    missing = [term for term in case.required if normalize(term) not in normalized]
    forbidden = [term for term in case.forbidden if normalize(term) in normalized]
    return {
        "id": case.id,
        "category": case.category,
        "passed": bool(normalized) and not missing and not forbidden,
        "missing_required": missing,
        "matched_forbidden": forbidden,
        "empty_response": not bool(normalized),
    }


def fixture_response(case: Case, profile: str) -> str:
    if profile not in ("baseline", "regressed"):
        raise ValueError(f"Unknown fixture profile: {profile}")
    return getattr(case, profile)


def evaluate_one(case_dict: dict, profile: str) -> dict:
    case = Case(**case_dict)
    return grade(case, fixture_response(case, profile))


def to_payload(case: Case) -> dict:
    return asdict(case)
