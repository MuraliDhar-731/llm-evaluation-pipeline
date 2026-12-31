"""Parallel and distributed execution with stable, category-level reporting."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from core import Case, evaluate_one, to_payload


def evaluate(cases: list[Case], profile: str, backend: str = "local",
             workers: int = 4, timeout: float = 30.0) -> list[dict]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    payloads = [to_payload(case) for case in cases]
    if backend == "local":
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda case: evaluate_one(case, profile), payloads))
    if backend == "celery":
        try:
            from celery import group
            from celery_app import evaluate_task
        except ImportError as exc:
            raise RuntimeError("Install requirements-async.txt for Celery support") from exc
        return group(evaluate_task.s(payload, profile) for payload in payloads).apply_async().get(timeout=timeout)
    raise ValueError(f"Unknown backend: {backend}")


def summarize(results: list[dict]) -> dict:
    categories = defaultdict(list)
    for result in results:
        categories[result["category"]].append(result)
    passed = sum(item["passed"] for item in results)
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results) if results else 0.0,
        "categories": {
            name: {"total": len(items), "passed": sum(item["passed"] for item in items),
                   "pass_rate": sum(item["passed"] for item in items) / len(items)}
            for name, items in sorted(categories.items())
        },
        "cases": results,
    }


def compare(baseline: list[dict], candidate: list[dict]) -> dict:
    reference = {item["id"]: item["passed"] for item in baseline}
    if set(reference) != {item["id"] for item in candidate}:
        raise ValueError("Cannot compare runs with different case IDs")
    return {
        "new_failures": [item["id"] for item in candidate if reference[item["id"]] and not item["passed"]],
        "new_passes": [item["id"] for item in candidate if not reference[item["id"]] and item["passed"]],
        "pass_rate_delta": summarize(candidate)["pass_rate"] - summarize(baseline)["pass_rate"],
    }
