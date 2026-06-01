from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when running:
# python src/v3_0_app_cli.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.v3_0_chat_agent import ChatAgent


def print_banner() -> None:
    print("--- TaxHarbor v0.1.0: IRS-grounded tax assistant ---")
    print("Local RAG over 2025 IRS sources. Ollama + FAISS + strict JSON validation.")
    print("Type 'exit' or 'quit' to end the session.")
    print()


def print_json_answer(answer: dict[str, Any]) -> None:
    """Print validated model output in stable readable JSON."""

    print("Assistant:")
    print(json.dumps(answer, indent=2, ensure_ascii=False))


def print_error_answer(answer: str) -> None:
    """Print graceful failure strings returned by ChatAgent."""

    print("Assistant:")
    print(answer)


def main() -> None:
    print_banner()

    print("Initializing agent and checking FAISS index...")

    try:
        agent = ChatAgent()
    except Exception as exc:
        print("Startup Error:")
        print(str(exc))
        print()
        print("Check that:")
        print("1. Ollama is installed and running.")
        print("2. The IRS chunks file exists at data/chunks/irs_2025_chunks.jsonl.")
        print("3. Required packages are installed from requirements.txt.")
        print("4. The project is being run from the repository root or with src on the Python path.")
        sys.exit(1)

    print("Agent is ready.")

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            if not user_input:
                continue

            print("Thinking...", end="\r", flush=True)

            final_answer = agent.run(user_input)

            # Clear the "Thinking..." line.
            print(" " * 80, end="\r", flush=True)

            if isinstance(final_answer, dict):
                print_json_answer(final_answer)
            else:
                print_error_answer(str(final_answer))

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            sys.exit(0)

        except Exception as exc:
            print(" " * 80, end="\r", flush=True)
            print("CLI Error:")
            print(str(exc))


if __name__ == "__main__":
    main()