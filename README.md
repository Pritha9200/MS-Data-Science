# InsightRetail India - MSc Data Science Major Project

## Project title
**AI-Powered Customer Voice Intelligence and Business Decision Platform**

Client identity: InsightRetail India (anonymised academic case study)  
Project ID: MSDS-MAJOR-CVI-001  
Program: Master of Science in Data Science

This is a reproducible working project package built from the four supplied source files. It includes the completed six-sheet analysis template, a 19-page written report answering all 36 project workbook questions, original source files, the Python pipeline, exported evidence tables, model artifacts and figures.

## 1. Package contents
- `data/` - supplied client dataset, competitor dictionary/guidance workbook, blank analysis template, and original mandatory project workbook.
- `deliverables/InsightRetail_Completed_Analysis_Workbook.xlsx` - completed supplied template plus raw data, executive summary, KPI analysis, segments, topics, model performance, quality checks and cluster-selection evidence.
- `deliverables/InsightRetail_Major_Project_Report.docx` - written response to Activities 1-12, research record, findings, recommendations, assumptions and limitations.
- `project_analysis.py` - reproducible analysis and modelling pipeline.
- `outputs/` - CSV evidence, trained model artifacts and generated charts from the verified run.
- `requirements.txt` - pinned Python package versions used for the verified run.

## 2. Software environment
Use Python 3.11 or later. The supplied `requirements.txt` pins package versions to improve reproducibility, including scikit-learn 1.8.0 for the clustering result shown in the report and workbook.

### Windows / PowerShell
```powershell
cd InsightRetail_Project
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python project_analysis.py --input "data/Client Data Set for Student Project Workbook.xlsx" --output outputs
```

### macOS / Linux
```bash
cd InsightRetail_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python project_analysis.py --input "data/Client Data Set for Student Project Workbook.xlsx" --output outputs
```

The input workbook must contain a `Customer Voice` sheet with the 15 expected columns. The script stops with an explicit error if required schema or range checks fail.

## 3. Step-by-step analytical workflow
1. Load the `Customer Voice` sheet and validate the expected schema.
2. Profile completeness, duplicate IDs, unique customers, numeric ranges and category values.
3. Standardise text case and whitespace without overwriting the original text.
4. Calculate the baseline KPIs and cross-tabulate issue, product, channel, region and feedback source.
5. Aggregate the feedback records by `Customer_ID` to prepare customer-level profiles.
6. Standardise five operational/behavioural features and compare K-Means solutions for K=2 through K=6. Rating, CSAT and sentiment are excluded from clustering inputs and used only for post-cluster profiling.
7. Train a text-only TF-IDF + Logistic Regression sentiment pipeline and evaluate it using four-fold `StratifiedGroupKFold`, grouping by `Customer_ID`.
8. Extract five exploratory themes using TF-IDF and Non-negative Matrix Factorisation (NMF).
9. Export data-quality checks, KPI/segment/topic tables, model metrics, fitted artifacts and figures.
10. Interpret findings with the explicit grain and dataset limitations; translate the strongest evidence into a proposed management action plan.

## 4. Verified baseline findings
- 2,400 feedback records and 1,114 distinct customer IDs.
- Negative feedback rate: 24.04%; average rating: 3.48/5; average CSAT: 3.46/5.
- Average resolution time: 11.26 hours.
- Customer Support has the highest negative rate among issue categories (28.67%).
- Electronics has the highest negative rate among product categories (26.29%).
- Store channel has the highest negative rate among channels (25.80%).
- Negative feedback records average 18.11 resolution hours versus 9.07 hours for positive records.
- The text-only sentiment model reaches 100% accuracy in all four customer-grouped folds. Treat this as a dataset-specific result only: labels are exactly derived from ratings and the comments are highly templated.
- K-Means K=2 was selected for interpretability. Its silhouette score is 0.1947; K=6 is marginally higher at 0.1948. This tiny difference does not establish a strong cluster structure. The verified K=2 result contains 773 lower-risk and 341 higher-risk customer profiles.

## 5. Critical limitations (do not remove from submission)
- The dataset has no date/timestamp field, so monthly, quarterly or year-over-year trends cannot be calculated.
- The competitor workbook contains only a data dictionary and metric guidance, not competitor observations. Numerical competitor benchmarking is not possible from the supplied files.
- Customer_Revenue_INR and Order_Count vary across records for the same Customer_ID. Treat them as record-associated until their true business grain is defined.
- Repeat_Purchase_Flag also varies across repeated customer records. Its 57.46% mean is a record-level flag rate, not a verified customer retention rate.
- Reference_Sentiment maps exactly to Rating (1-2 Negative, 3 Neutral, 4-5 Positive). The perfect text-model score is not evidence of production readiness.
- The negative-feedback-associated revenue sum is an exposure proxy only, not proven lost revenue, churn value or profit impact.
- K-Means cluster separation is modest and the clusters are exploratory. They are not churn predictions.
- The data is observational; associations do not prove causation.

## 6. Before submission
1. Fill in your name, enrolment number, batch and submission date in the report/workbook where required.
2. Open the Python package and run the script in your own environment. Keep the run evidence/screenshots requested by your institution.
3. Check all institution-specific formatting, citation, declaration and LMS upload rules.
4. Be prepared to explain the feature choices, model validation, limitations and business recommendations during review/viva.

The workbook/report are prepared as a detailed academic working draft. Confirm any institution-specific requirements and ensure the submitted work reflects your own understanding and verification.
