"""CLI entry point for the AI-100 final project debugging lab."""

from __future__ import annotations

from bug_cases import BUG_CASES
from fixed_model import run_fixed_model


def _print_menu() -> None:
    print("\nAI-100 Final Project Debugging Lab")
    print("1. Run fixed model")
    for index in range(1, 11):
        print(f"{index + 1}. Run bug case {index}")
    print("12. Run all bug cases")
    print("0. Exit")


def _run_bug_case(case_id: int) -> None:
    try:
        BUG_CASES[case_id]()
    except RuntimeError as exc:
        print(exc)


def _run_all_bug_cases() -> None:
    for case_id in range(1, 11):
        print(f"\nRunning bug case {case_id}")
        _run_bug_case(case_id)


def main() -> None:
    while True:
        _print_menu()
        choice = input("Select an option: ").strip()

        if choice == "0":
            print("Exiting Debugging Lab.")
            break
        if choice == "1":
            try:
                run_fixed_model()
            except RuntimeError as exc:
                print(exc)
            continue
        if choice == "12":
            _run_all_bug_cases()
            continue
        if choice.isdigit():
            numeric_choice = int(choice)
            if 2 <= numeric_choice <= 11:
                _run_bug_case(numeric_choice - 1)
                continue

        print("Invalid option. Please enter a number from the menu.")


if __name__ == "__main__":
    main()
