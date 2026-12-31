<p align="center">
  <img align="left" src="Completed_Project_Documentation/branding/cdac-bangalore-readme.png" alt="C-DAC Bangalore" width="133" height="58">
  <img align="right" src="Completed_Project_Documentation/branding/acts-readme.png" alt="ACTS" width="133" height="58">
  <strong>Built with</strong><br>
  Python · FastAPI · Svelte<br>
  XGBoost · TreeSHAP · SQLite
</p>

# ReturnIQ — E-Commerce Return Risk Intelligence

**C-DAC Bangalore · PGCP-AI · Project 18 · August 2026 batch**

ReturnIQ estimates the likelihood of an e-commerce return using information available at checkout. It explains each risk score, estimates refund exposure in rupees, and helps sellers evaluate actions such as sizing guidance, packaging checks and delivery updates.

## What the project does

| Capability | How ReturnIQ uses it |
| --- | --- |
| Checkout risk | Scores orders and identifies the factors that contributed to each prediction. |
| Financial exposure | Estimates refund and handling costs so sellers can prioritize outreach. |
| Seller dashboard | Brings order scoring, portfolio analytics and model monitoring into one workflow. |
| Intervention tracking | Records which actions were assigned and what happened after the return window. |

## Project team and collaborators

| GitHub profile | Team member | Project focus |
| :---: | --- | --- |
| <a href="https://github.com/Abs6187"><img src="https://avatars.githubusercontent.com/u/129143621?s=88&v=4" width="44" height="44" alt="Abhay Gupta"></a> | [Abhay Gupta](https://github.com/Abs6187) | Project lead, coordination and API integration |
| <a href="https://github.com/anish-2001"><img src="https://avatars.githubusercontent.com/u/333480457?s=88&v=4" width="44" height="44" alt="Anish Kumar"></a> | [Anish Kumar](https://github.com/anish-2001) | Model training and evaluation |
| <a href="https://github.com/shivi-prajapati"><img src="https://avatars.githubusercontent.com/u/162110417?s=88&v=4" width="44" height="44" alt="Shivi Prajapati"></a> | [Shivi Prajapati](https://github.com/shivi-prajapati) | Dashboard and prediction explanations |
| <a href="https://github.com/Hemant-2704"><img src="https://avatars.githubusercontent.com/u/138379432?s=88&v=4" width="44" height="44" alt="Hemant Singh Rathore"></a> | [Hemant Singh Rathore](https://github.com/Hemant-2704) | Dataset sourcing and exploratory analysis |
| <a href="https://github.com/AbhishekJadhav111"><img src="https://avatars.githubusercontent.com/u/206343809?s=88&v=4" width="44" height="44" alt="Abhishek Anil Jadhav"></a> | [Abhishek Anil Jadhav](https://github.com/AbhishekJadhav111) | Data cleaning and feature engineering |

## Software publication roadmap

| Phase | Scope | Publication status |
| --- | --- | --- |
| 1 | Problem definition and synthetic dataset foundation | [Source and setup](data/README.md) |
| 2 | Software requirements and system design | [Approved SRS](Completed_Project_Documentation/README.md) |
| 3 | Return labels, temporal splits and checkout feature engineering | [Source and setup](returniq/README.md) |
| 4 | XGBoost, neural model comparison and model evaluation | [Training and results](reports/README.md) |
| 5 | TreeSHAP, threshold selection and rupee-denominated return exposure | Planned source release |
| 6 | FastAPI public prediction and seller APIs | Planned source release |
| 7 | Svelte seller dashboard and prediction explanations | Planned source release |
| 8 | Portfolio analytics, audit and model monitoring | Planned source release |
| 9 | Intervention experiments and outcome tracking | Planned source release |
| 10 | Integrated software, tests and demonstration | Planned source release |

## Phase 1 — Dataset foundation

The first software publication includes the Python simulator, the six-table data dictionary and instructions to reproduce the dataset. See [Phase 1 setup](data/README.md).

## Phase 2 — Approved SRS

The mentor approved revision 1.3 on 13 December 2026. The [SRS documentation package](Completed_Project_Documentation/README.md) includes the PDF and Word files, two reference editions, and the color PlantUML diagrams.

## Phase 3 — Checkout features

[Build and verify the ReturnIQ feature matrix](returniq/README.md) with 30-day labels, prior customer history and a chronological holdout.

## Phase 4 — Model training and evaluation

[Run the comparison](reports/README.md) on 19 checkout features. On 9,326 mature synthetic holdout orders, XGBoost achieved a ROC-AUC of 0.796 and the multilayer perceptron achieved 0.773.

The approved Software Design Document, revision 1.0 dated 31 December 2026, is available as [PDF](Completed_Project_Documentation/SDD_PGCP_CD_00004.pdf) and [Word](Completed_Project_Documentation/SDD_PGCP_CD_00004.docx). It covers the complete system, including features scheduled for later releases.

## Data and starter notebook

- [ReturnIQ Ecommerce Returns on Kaggle](https://www.kaggle.com/datasets/abhaygupta619/returniq-ecommerce-returns/data) contains 49,000 orders across six linked CSVs, covering customers, products, orders, basket lines, returns and reviews.
- [ReturnIQ 30-Day Return Baseline](https://www.kaggle.com/code/abhaygupta619/returniq-30-day-return-baseline) shows how to join the tables, build the return label and train a baseline on earlier orders.
