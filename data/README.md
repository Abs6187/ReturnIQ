# Phase 1 — Dataset foundation

ReturnIQ is designed to estimate the probability of an order being returned within a 30-day observation window using information available at checkout. Phase 1 establishes the synthetic order data that subsequent feature engineering, training, and evaluation will use.

## Run the dataset generator

From the repository root, with Python 3.10 or newer installed, run the following.

```bash
python -m pip install -r requirements.txt
python data/build_dataset.py
```

The dataset generator uses a fixed random seed (42) and writes six CSVs to `data/raw/`. The released dataset contains 49,000 orders over October 2024 to September 2026. The exact released CSVs are also available from [Kaggle](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns/data).

| Table | Released rows | Content |
| --- | ---: | --- |
| customers.csv | 9,000 | Synthetic customer reference data |
| products.csv | 600 | Product catalog |
| orders.csv | 49,000 | Checkout records and subsequent delivery duration |
| order_items.csv | 71,868 | Product lines, quantities, prices, discounts and catalog ratings |
| returns.csv | 10,794 | Recorded return events, reasons and refunds |
| reviews.csv | 49,000 | Scripted post-purchase reviews |

The [data dictionary](ReturnIQ_Kaggle_Data_Dictionary.txt) documents the table schemas and join keys. Customer and product fields use synthetic identifiers. The simulator defines return probabilities using basket, payment, category, customer history, and delivery factors. Outcomes are sampled from those probabilities.

For the later checkout prediction phase, realized delivery duration, return details and scripted post-purchase reviews are unavailable at the moment of checkout. The label and feature-engineering phase will enforce those timing boundaries.

## Phase 1 deliverables

- [Dataset generator](build_dataset.py)
- [Released dataset and data card](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns/data)
- [Data dictionary](ReturnIQ_Kaggle_Data_Dictionary.txt)
- [Python dependencies](../requirements.txt)
