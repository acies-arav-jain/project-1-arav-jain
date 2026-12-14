from pathlib import Path

import pandas as pd

from app.llm import complete
from app.llm_clf import (
    build_few_shot_prompt,
    build_zero_shot_prompt,
    load_few_shot_examples,
    parse_prediction,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

N_REQUESTS = 50


def measure_approach(test_df, approach, examples=None):
    results = []

    sample_df = test_df.head(N_REQUESTS)

    print(f"\nMeasuring {approach.replace('_', ' ').title()}...")

    for _, row in sample_df.iterrows():
        if approach == "zero_shot":
            prompt = build_zero_shot_prompt(row["text"])
        else:
            prompt = build_few_shot_prompt(row["text"], examples)

        response = complete(prompt, use_cache=False)

        prediction = parse_prediction(response.text)

        results.append(
            {
                "actual_label": row["label"],
                "predicted_label": prediction,
                "latency_ms": response.latency_s * 1000,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        )

    return pd.DataFrame(results)


def print_summary(approach, results):

    print(f"\n{'=' * 50}")
    print(f"{approach.replace('_', ' ').upper()} RESULTS")
    print(f"{'=' * 50}")

    median_latency = results["latency_ms"].median()
    p95_latency = results["latency_ms"].quantile(0.95)

    avg_input_tokens = results["input_tokens"].mean()
    avg_output_tokens = results["output_tokens"].mean()

    total_input_tokens = results["input_tokens"].sum()
    total_output_tokens = results["output_tokens"].sum()

    invalid_outputs = (results["predicted_label"] == "INVALID_OUTPUT").sum()

    print(f"Total requests:        {len(results)}")
    print(f"Median latency:        {median_latency:.2f} ms")
    print(f"95th percentile:       {p95_latency:.2f} ms")
    print(f"Average input tokens:  {avg_input_tokens:.2f}")
    print(f"Average output tokens: {avg_output_tokens:.2f}")
    print(f"Total input tokens:    {total_input_tokens}")
    print(f"Total output tokens:   {total_output_tokens}")
    print(f"Invalid outputs:       {invalid_outputs}")


def main():

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_llm_df = pd.read_csv(DATA_DIR / "test_llm.csv")

    examples = load_few_shot_examples(train_df, n_per_label=2)

    zero_shot_results = measure_approach(
        test_llm_df,
        "zero_shot",
    )

    few_shot_results = measure_approach(
        test_llm_df,
        "few_shot",
        examples,
    )

    print_summary("zero_shot", zero_shot_results)
    print_summary("few_shot", few_shot_results)


if __name__ == "__main__":
    main()
