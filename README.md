# Project 1

## Problem

This problem helps automate the process of classifying customer feedback tickets into "Labels" (feedback categories). Below are my definitions of each label:

1. <u>ACCOUNT</u>: Feedback related to managing user accounts, including creating or deleting accounts, updating account information, recovering passwords, resolving registration problems, and switching between account types or subscription tiers.
2. <u>CANCEL</u>: Feedback concerning cancellation or early termination fees, including enquiries about applicable charges, withdrawal penalties, and fees associated with terminating a service or subscription.
3. <u>CONTACT</u>: Feedback related to reaching the company's customer support, including enquiries about customer service availability, contact hours, and requests to speak directly with a human representative or support agent.
4. <u>DELIVERY</u>: Feedback concerning delivery methods and timelines, including enquiries about available shipping options and how long customers can expect their orders to take to arrive.
5. <u>FEEDBACK</u>: Feedback related to sharing customer opinions and experiences with the company, including submitting complaints about products or services and writing or posting reviews.
6. <u>INVOICE</u>: Feedback concerning accessing and obtaining invoices, including locating, viewing, retrieving, and downloading invoices or bills associated with purchases or transactions.
7. <u>ORDER</u>: Feedback related to managing purchases and orders, including placing new orders, modifying existing orders, cancelling purchases, and tracking order status.
8. <u>PAYMENT</u>: Feedback concerning payment methods and payment-related problems, including enquiries about accepted payment options and reporting issues or errors encountered during payment transactions.
9. <u>REFUND</u>: Feedback related to the refund process, including understanding refund eligibility and policies, requesting reimbursement for purchases, and checking the status or progress of refund requests.
10. <u>SHIPPING</u>: Feedback concerning the management of shipping addresses, including adding or setting up new delivery addresses and modifying existing shipping addresses.
11. <u>SUBSCRIPTION</u>: Feedback related to subscribing to or unsubscribing from the company's newsletter, including enquiries about newsletter subscriptions and managing newsletter preferences.

## Design

```mermaid
flowchart TD
    raw["Bundled Bitext CSV"] --> prepare["data/prepare_tickets.py"]
    prepare --> split{"Stratified data split"}
    split --> train["train.csv"]
    split --> val["val.csv"]
    split --> test["test.csv<br/>(held-out test set)"]
    test --> llm["test_llm.csv<br/>(500-row stratified sample)"]

    train --> baseline["src/app/baseline.py<br/>Fit TF-IDF + Logistic Regression"]
    baseline --> model["Trained classifier"]
    model --> predict["Predict validation labels"]
    val --> predict
    predict --> metrics["src/app/metrics.py<br/>Accuracy, macro F1,<br/>classification report, confusion matrix"]
    metrics --> results["Validation performance"]
```

The baseline trains on `train.csv` and evaluates on `val.csv`. `test.csv` and its
500-row `test_llm.csv` sample are held out and are not used by the current baseline.

## Trade-offs

What was chosen over what, and why.

## Results

### TF-IDF + Logistic Regression

| N-gram Configuration          | Accuracy | Macro F1 | Median Latency (in ms) | Slowest 5% latency (in ms) | Number of Incorrect Predictions | Cost per 1,000 tickets |
| ----------------------------- | -------- | -------- | ---------------------- | -------------------------- | ------------------------------- | ---------------------- |
| Unigrams Only                 | 0.9970   | 0.9971   | 0.3279                 | 0.5811                     | 11                              |                        |
| Unigrams + Bigrams            | 0.9965   | 0.9967   | 0.3243                 | 1.1999                     | 13                              |                        |
| Unigrams + Bigrams + Trigrams | 0.9962   | 0.9963   | 0.3272                 | 0.4068                     | 14                              |                        |

## How to run

```bash
cp .env.example .env      # fill in real values
uv sync                   # install dependencies
uv run python -m app.main # run the app
uv run ruff check .       # lint
uv run ruff format --check .
uv run pytest             # tests
```
