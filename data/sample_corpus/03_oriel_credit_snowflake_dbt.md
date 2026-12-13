---
doc_id: oriel-credit-platform
doc_type: project_doc
role_tags: [data_engineering, ai_engineering]
---
# Oriel Credit - UK Consumer-Lending Data Platform (Amdari)

## Snowflake Ingestion and Leakage-Checked ML Feature Table
Built the end-to-end consumer-lending data platform for a five-role cross-functional team (Product Manager, Business Analyst, Data Analyst, Data Scientist, and Data Engineer). Nine Google Drive extracts totalling 330,000+ rows were ingested into Snowflake using self-hosted Airbyte. Staging layers, a loan-performance analytics mart, and a leakage-checked machine learning feature table for the data scientists were built and verified with 77 automated quality and leakage checks.

## Automated Risk-Ranked Collections Call List
Using the data scientists' delinquency risk scores, an automated daily Snowflake Task generates a prioritised collections call list ranked by expected money at risk. Evaluating the ranked queue against alphabetical calling showed that the top 130 calls cover GBP 126,577 at risk compared to GBP 52,428 called alphabetically, delivering a 2.4x lift in capital protected per calling shift.
