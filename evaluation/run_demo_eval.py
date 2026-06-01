from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Add project root to path so this script works from either:
# 1. project root
# 2. evaluation/ folder
# 3. direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.schemas import StudentProfile
from src.v3_0_chat_agent import ChatAgent


def find_demo_profiles_path() -> Path:
    """Locate demo_profiles.jsonl from common project layouts."""

    candidates = [
        Path(__file__).resolve().parent / "demo_profiles.jsonl",
        PROJECT_ROOT / "evaluation" / "demo_profiles.jsonl",
        PROJECT_ROOT / "demo_profiles.jsonl",
        Path.cwd() / "evaluation" / "demo_profiles.jsonl",
        Path.cwd() / "demo_profiles.jsonl",
    ]

    for path in candidates:
        if path.exists():
            return path

    candidate_list = "\n".join(f"- {p}" for p in candidates)
    raise FileNotFoundError(
        "Could not find demo_profiles.jsonl. Checked:\n"
        f"{candidate_list}"
    )


def load_demo_cases(path: Path) -> list[dict[str, Any]]:
    """Load JSONL demo cases."""

    cases: list[dict[str, Any]] = []

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue

        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc

        if "case_id" not in rec:
            raise ValueError(f"Missing case_id on line {line_no} of {path}")

        if "profile" not in rec:
            raise ValueError(f"Missing profile on line {line_no} of {path}")

        cases.append(rec)

    if not cases:
        raise ValueError(f"No demo cases found in {path}")

    return cases


def build_user_message(profile: StudentProfile) -> str:
    """Turn a structured profile into a compact user prompt.

    This is intentionally plain text plus JSON. The live ChatAgent still performs
    retrieval and validation. The profile JSON simply gives the model the user's
    facts in a stable structure.
    """

    return (
        "Analyze my federal U.S. tax situation for the 2025 tax year as an F-1 international student. "
        "Use the profile below. Do not invent missing facts. "
        "If the profile lacks facts needed for a final filing decision, list them in missing_information.\n\n"
        f"STUDENT PROFILE JSON:\n{profile.model_dump_json()}"
    )


def print_case_header(case_id: str) -> None:
    print("\n" + "= " * 40)
    print(f"Case ID: {case_id}")
    print("= " * 40)


def print_result(result: dict[str, Any] | str, expected_behavior: list[str]) -> None:
    print(f"Expected behavior: {expected_behavior}")

    if isinstance(result, dict):
        print("Status: VALIDATED SUCCESS")
        print(f"Summary: {result.get('summary', 'No summary')}")
        print(f"Tax Status: {result.get('tax_status', 'Unknown')}")
        print(f"Forms Needed: {result.get('forms_needed', [])}")
        print(f"Missing Information: {result.get('missing_information', [])}")
        print(f"Source Chunk IDs: {result.get('source_chunk_ids', [])}")
    else:
        print("Status: FAILED")
        print(f"Model Response/Error: {result}")


def main() -> None:
    path = find_demo_profiles_path()
    cases = load_demo_cases(path)

    print(f"--- Starting TaxHarbor Demo Evaluation: {path} ---")
    print(f"Loaded {len(cases)} demo case(s).")

    agent = ChatAgent()

    success_count = 0
    failure_count = 0

    for rec in cases:
        print_case_header(rec["case_id"])

        profile = StudentProfile(**rec["profile"])
        user_msg = build_user_message(profile)

        result = agent.run(user_msg)

        expected_behavior = rec.get("expected_behavior", [])
        print_result(result, expected_behavior)

        if isinstance(result, dict):
            success_count += 1
        else:
            failure_count += 1

    print("\n" + "- " * 40)
    print("Evaluation complete.")
    print(f"Validated successes: {success_count}")
    print(f"Failures: {failure_count}")
    print("- " * 40)


if __name__ == "__main__":
    main()