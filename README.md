# ReturnIQ — E-Commerce Return Risk Intelligence

**C-DAC Bangalore · PGCP-AI · Project 18 · August 2026 batch**

ReturnIQ estimates the probability that an e-commerce order will be returned using information available at checkout. It explains each score, estimates refund exposure in rupees, and helps sellers evaluate interventions such as sizing guidance, packaging checks, and delivery updates.

## Project team and collaborators

| Team member | Project focus |
| --- | --- |
| [Abhay Gupta](https://github.com/Abs6187) | Project lead, coordination and API integration |
| [Anish Kumar](https://github.com/Anish-2001) | Model training and evaluation |
| [Shivi Prajapati](https://github.com/shivi-prajapati) | Dashboard and prediction explanations |
| [Hemant Singh Rathore](https://github.com/Hemant-2704) | Dataset sourcing and exploratory analysis |
| [Abhishek Anil Jadhav](https://github.com/AbhishekJadhav111) | Data cleaning and feature engineering |

## Week-by-week project walkthrough

The weeks below group the project work into a walkthrough, from problem definition through pilot evaluation.

| Week | Focus | Project work |
| --- | --- | --- |
| 1 | Problem and dataset | Defined the checkout use case and generated 49,000 synthetic orders with customer, product, order-item, return, and refund records. |
| 2 | Labels and checkout features | Used a 30-day return window, kept immature labels pending, and built features from information available at scoring time. |
| 3 | Classifier and holdout evaluation | Compared logistic regression, random forest, and XGBoost. Applied SMOTE during training and evaluated on a later cohort. |
| 4 | Explanations and costs | Used TreeSHAP to explain scores, trained a refund estimator, and selected a risk threshold using intervention costs and review capacity. |
| 5 | Seller workflow | Built FastAPI scoring and explanation endpoints, seller CSV import, and a Svelte dashboard for risk review and what-if analysis. |
| 6 | Analytics and monitoring | Added segment and cohort reporting, prediction auditing, feature drift checks, and a candidate evaluation step for retraining. |
| 7 | Intervention pilot | Added randomized treatment and control assignment, action and outcome tracking, and reporting that accounts for pending outcomes. |
| 8 | Verification and review | Checked single-order and CSV scoring, verified explanation arithmetic, and prepared the project report and demonstration. |

## Held-out evaluation

The saved model was evaluated on **9,326 synthetic orders** held out by time. The return rate in this cohort was **15.4%**.

| Metric | Result |
| --- | ---: |
| ROC-AUC | 0.802 |
| Average precision | 0.449 |
| F1 | 0.471 |
| Orders flagged at the 0.30 threshold | 21.1% |
| Refund mean absolute error on returned orders | ₹453.71 |

The savings estimates depend on assumptions about intervention cost and effectiveness. Measuring actual return reduction requires a seller pilot with observed outcomes.

## Public dataset

The data card and CSVs are available on Kaggle. [ReturnIQ Ecommerce Returns](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns/data)
