# AI-100 Final Project

Student: Aaryan Chaudhuri  
Course: AI-100  
Project theme: Debugging a deep learning classifier for a synthetic video game boss-fight prediction task

## Project Overview

This final project extends my AI-100 midterm project into a debugging lab. The original system is a binary classification model that predicts whether a player defeats a video game boss on the first attempt.

The model uses four gameplay-style features:

- `player_level`
- `weapon_upgrade`
- `prior_attempts`
- `reaction_time_ms`

The target label is:

- `1` = player wins on the first attempt
- `0` = player loses on the first attempt

Because no real gameplay dataset was available, the project uses synthetic data. The clean model shows a correct machine learning pipeline, while the bug-case files intentionally introduce 10 different AI system failures for debugging and reflection.

## Repository Guide

| Path | Purpose |
|---|---|
| `Aaryan C- AI-100 Final Report.pdf` | Final written report. This explains the original AI system, debugging method, all 10 bug cases, GenAI reflection process, and what I learned about AI systems. |
| `bug_case_table.xlsx` | Spreadsheet table for all 10 bug cases. It includes the original snippet, buggy snippet, initial reflection, GenAI label, GenAI guidance, revised reflection, and final fix. |
| `Code & Misc/main.py` | Command-line menu for running the fixed model or any of the 10 bug cases. |
| `Code & Misc/fixed_model.py` | Clean working version of the neural network pipeline. |
| `Code & Misc/bug_cases.py` | Ten intentional bug cases matching the assignment requirements. |
| `Code & Misc/requirements.txt` | Python dependencies needed to run the code. |

## Code Structure

The code is located in the `Code & Misc` folder.

`fixed_model.py` contains the clean reference system. It:

- generates synthetic gameplay data
- splits the data into training and test sets
- uses `StandardScaler`
- builds a Keras neural network
- trains with early stopping
- evaluates with accuracy, confusion matrix, and classification report

`bug_cases.py` contains the 10 required intentional bug cases:

1. Missing feature scaling
2. Wrong output activation
3. Data leakage by fitting the scaler on test data
4. Wrong loss function
5. No train/test split
6. Random labels
7. Extremely high learning rate
8. No early stopping
9. Extreme class imbalance
10. Wrong feature order during prediction

`main.py` provides a simple menu so the fixed model and bug cases can be run from one place.

## How to Run

From the repository root:

```bash
cd "Code & Misc"
pip install -r requirements.txt
python main.py
```

If your system uses `python3` instead of `python`, use:

```bash
cd "Code & Misc"
pip3 install -r requirements.txt
python3 main.py
```

The menu will show:

```text
AI-100 Final Project Debugging Lab
1. Run fixed model
2. Run bug case 1
...
11. Run bug case 10
12. Run all bug cases
0. Exit
```

## How the Written Components Connect

The report and spreadsheet are meant to be read together.

- The PDF report explains the project as a complete reflection and debugging narrative.
- The Excel table provides the detailed case-by-case evidence required by the assignment.
- The code files show the clean model and executable bug cases.

For each bug case, the project documents:

- the original code snippet
- the modified buggy snippet
- the initial self-reflection
- the GenAI label
- the GenAI guidance
- the revised reflection
- the final fix

## Notes for Review

The project is intentionally simple and focused. It does not use API keys or live GenAI calls. The GenAI portion is documented through the report and spreadsheet, following the assignment's reflection process.

The CLI uses option `12` for "Run all bug cases" because options `2` through `11` are used for the 10 individual bug cases.
