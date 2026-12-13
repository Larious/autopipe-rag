---
doc_id: creatorpulse-marketpulse
doc_type: project_doc
role_tags: [data_engineering]
---
# CreatorPulse Media ELT and MarketPulse Real-Time Streaming (Amdari)

## CreatorPulse Media YouTube ELT Pipeline with Quota Guard
Built a scheduled daily Python ELT pipeline extracting channel and video statistics from the YouTube Data API v3 for a curated shortlist of 20-30 Data and AI educator channels in 50-ID batches. The loader writes into Snowflake RAW via write_pandas with exponential retries, same-day deduplication, an 8,000-unit quota guard strictly below the 10,000-unit daily API cap, and GitHub Actions scheduling with automated failure alerts.

## CreatorPulse dbt Core Star Schema and Least-Privilege RBAC
Modelled STAGING and star-schema MARTS layers in dbt Core across three least-privilege Snowflake roles (loader, transformer, and read-only reporter). Standardised inconsistent upstream API fields into single-definition KPIs with daily snapshots for subscriber-growth and view-velocity tracking, automated dbt tests (unique, not_null, relationships, accepted_values), lineage documentation, and five read-only Power BI charts.

## MarketPulse Analytics Kafka KRaft Producer
Built a containerised real-time stock market streaming pipeline pulling 5-minute intraday bars (TSLA, MSFT, GOOGL) from the Alpha Vantage API via a Python kafka-python producer with structured error logging into an Apache Kafka 7.4 broker running in KRaft mode with split internal and external listeners and zero ZooKeeper dependency.

## MarketPulse PySpark Structured Streaming and Docker Stack
Processed the stock_analysis Kafka topic in Apache Spark 3.5 using PySpark Structured Streaming across containerised master and worker nodes. The stream parses raw JSON against an explicit schema, casts timestamps, maintains Spark checkpointing for fault tolerance, and writes micro-batches via foreachBatch JDBC into PostgreSQL 17 for Power BI reporting across a 7-service Docker Compose stack (including Kafka UI, Spark Master UI, and pgAdmin).
