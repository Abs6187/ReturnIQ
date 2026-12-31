# Phase 4 model comparison

Run these commands from the repository root with Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt pytest
python data/build_dataset.py
python -m returniq.compare_models --artifact models/comparison.joblib
python -m pytest -q tests
```

The comparison writes [model_comparison.json](model_comparison.json). Use `--output` to choose another report path. The optional local bundle contains both classifiers, the MLP scaler, feature encoders and model thresholds. Generated datasets and trained binaries are excluded from Git.

## Evaluation design

The default observation cutoff is 30 September 2026. Of 49,000 synthetic orders, 2,590 have incomplete follow-up and remain unlabeled. The deadline must precede the cutoff even for an early return. Unlike the Phase 3 feature example, evaluation also excludes pending orders and reserves a separate validation period.

| Split | Orders | Last order date |
| --- | ---: | --- |
| Fit | 29,789 | 5 December 2025 |
| Validation | 3,559 | 1 March 2026 |
| Test | 9,326 | 30 August 2026 |

The remaining 3,736 mature orders fall in the gaps between splits. Labels must mature before the next period begins. Both models use the same 19 checkout features. Encoders and scaling use original fitting rows. SMOTE balances the classifier fitting sample to a minority-to-majority ratio of 0.50.

Validation selects the number of trees or training epochs and an alert threshold for each model. The threshold sweep minimizes missed return costs and unnecessary outreach costs under a 25% validation alert cap. A missed return costs the average validation refund on returns plus ₹200. An unnecessary contact costs ₹125. The cap applies to validation and does not guarantee the same alert volume on future orders.

## Recorded holdout results

| Model | Threshold | ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.35 | 0.7955 | 0.4272 | 0.4913 | 0.4570 |
| MLP (32 and 16 hidden units) | 0.35 | 0.7725 | 0.3646 | 0.5462 | 0.4373 |

XGBoost had higher precision. The MLP identified a larger share of returns. These results describe the synthetic holdout. Library versions and the training seed are recorded in the report.

## Earlier design benchmark

The [archived T4 report](model_comparison_t4.json) contains the XGBoost, MLP and TabM comparison cited in the [approved SDD](../Completed_Project_Documentation/SDD_PGCP_CD_00004.pdf). It used an earlier feature layout with a category return rate and a constant delivery duration. The current command trains XGBoost and the MLP without those two columns. It leaves the archived report unchanged.
