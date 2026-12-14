import os
from dotenv import load_dotenv
from pathlib import Path
from app.llm import complete
import pandas as pd
from app.metrics import score_classifier

load_dotenv()
api_key = os.getenv("LLM_API_KEY")
model = os.getenv("LLM_MODEL")

def load_label_definitions():
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    definitions_file = data_dir / "label_definitions.txt"
    if not definitions_file.is_file():
        definitions_file = data_dir / "label_definitons.txt"

    label_definitions = {}

    with open(definitions_file, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            label, definition = line.split(":", maxsplit=1)
            label_definitions[label.strip()] = definition.strip()

    return label_definitions


LABEL_DEFINITIONS = load_label_definitions()
ALLOWED_LABELS = set(LABEL_DEFINITIONS.keys())
INVALID_OUTPUT = "INVALID_OUTPUT"


# --------------------------------------------------
# 2. Build zero-shot prompt
# --------------------------------------------------

def build_zero_shot_prompt(text):
    categories = "\n".join(
        f"- {label}: {definition}"
        for label, definition in LABEL_DEFINITIONS.items()
    )

    prompt = f"""
Classify the following customer support message into exactly one category.

Categories:
{categories}

Instructions:
- Select the single most appropriate category.
- Reply with the category name only, in capital letters.
- Do not provide explanations or additional text.
- Do not invent new categories.

<message>
{text}
</message>
"""
    return prompt


# --------------------------------------------------
# 3. Select few-shot examples
# --------------------------------------------------

def load_few_shot_examples(train_df, n_per_label=2):
    examples = (
        train_df.groupby("label", group_keys=False)
        .sample(n=n_per_label, random_state=42)
        .reset_index(drop=True)
    )

    return examples


# --------------------------------------------------
# 4. Build few-shot prompt
# --------------------------------------------------

def build_few_shot_prompt(text, examples):
    categories = "\n".join(
        f"- {label}: {definition}"
        for label, definition in LABEL_DEFINITIONS.items()
    )

    example_text = ""

    for _, row in examples.iterrows():
        example_text += (
            f"\nMessage: {row['text']}\n"
            f"Correct category: {row['label']}\n"
        )

    prompt = f"""
Classify the following customer support message into exactly one category.

Categories:
{categories}

Here are examples of correctly classified customer messages:

{example_text}

Instructions:
- Select the single most appropriate category.
- Reply with the category name only, in capital letters.
- Do not provide explanations or additional text.
- Do not invent new categories.

New message:
{text}

Category:
"""

    return prompt


# --------------------------------------------------
# 5. Parse and validate LLM predictions
# --------------------------------------------------

def parse_prediction(response_text):
    if not response_text:
        return INVALID_OUTPUT

    prediction = response_text.strip().upper()

    if prediction in ALLOWED_LABELS:
        return prediction

    return INVALID_OUTPUT


# --------------------------------------------------
# 6. Zero-shot classification
# --------------------------------------------------

def classify_zero_shot(text):
    prompt = build_zero_shot_prompt(text)

    response = complete(prompt)

    return parse_prediction(response.text)


# --------------------------------------------------
# 7. Few-shot classification
# --------------------------------------------------

def classify_few_shot(text, examples):
    prompt = build_few_shot_prompt(text, examples)

    response = complete(prompt)

    return parse_prediction(response.text)


# --------------------------------------------------
# 8. Main function
# --------------------------------------------------

def main():
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"

    # Load datasets
    train_df = pd.read_csv(data_dir / "train.csv")
    test_llm_df = pd.read_csv(data_dir / "test_llm.csv")

    print(f"Loaded {len(train_df)} training tickets.")
    print(f"Loaded {len(test_llm_df)} test tickets.")

    # Select few-shot examples from training data
    examples = load_few_shot_examples(
        train_df,
        n_per_label=2,
    )

    print(f"Selected {len(examples)} few-shot examples.")

    zero_shot_predictions = []
    few_shot_predictions = []

    # Run both approaches on the same test tickets
    for index, text in enumerate(test_llm_df["text"], start=1):

        zero_shot_prediction = classify_zero_shot(text)
        few_shot_prediction = classify_few_shot(text, examples)

        zero_shot_predictions.append(zero_shot_prediction)
        few_shot_predictions.append(few_shot_prediction)

        if index % 25 == 0 or index == len(test_llm_df):
            print(
                f"Classified {index}/{len(test_llm_df)} tickets "
                "using both approaches."
            )

    # Store predictions
    results_df = test_llm_df.copy()

    results_df["zero_shot_prediction"] = zero_shot_predictions
    results_df["few_shot_prediction"] = few_shot_predictions

    # Count invalid outputs
    zero_shot_invalid = zero_shot_predictions.count(INVALID_OUTPUT)
    few_shot_invalid = few_shot_predictions.count(INVALID_OUTPUT)

    # Print zero-shot results
    print("\n" + "=" * 50)
    print("ZERO-SHOT CLASSIFICATION RESULTS")
    print("=" * 50)

    print(f"Total tickets: {len(test_llm_df)}")
    print(f"Invalid outputs: {zero_shot_invalid}")

    score_classifier(
        results_df["label"],
        results_df["zero_shot_prediction"],
        sorted(ALLOWED_LABELS),
    )

    # Print few-shot results
    print("\n" + "=" * 50)
    print("FEW-SHOT CLASSIFICATION RESULTS")
    print("=" * 50)

    print(f"Total tickets: {len(test_llm_df)}")
    print(f"Invalid outputs: {few_shot_invalid}")

    score_classifier(
        results_df["label"],
        results_df["few_shot_prediction"],
        sorted(ALLOWED_LABELS),
    )

    # Save individual prediction files
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    zero_shot_df = test_llm_df.copy()
    zero_shot_df["predicted_label"] = zero_shot_predictions

    few_shot_df = test_llm_df.copy()
    few_shot_df["predicted_label"] = few_shot_predictions

    zero_shot_file = output_dir / "llm_zero_shot_predictions.csv"
    few_shot_file = output_dir / "llm_few_shot_predictions.csv"
    comparison_file = output_dir / "llm_comparison.csv"

    zero_shot_df.to_csv(zero_shot_file, index=False)
    few_shot_df.to_csv(few_shot_file, index=False)
    results_df.to_csv(comparison_file, index=False)

    print("\n" + "=" * 50)
    print("OUTPUT FILES SAVED")
    print("=" * 50)

    print(f"Zero-shot predictions: {zero_shot_file}")
    print(f"Few-shot predictions: {few_shot_file}")
    print(f"Combined comparison: {comparison_file}")


if __name__ == "__main__":
    main()