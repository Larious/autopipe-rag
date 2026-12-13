---
doc_id: autopipe-aws-and-tools
doc_type: project_doc
role_tags: [data_engineering, ai_engineering, ai_automation]
---
# Job Search AutoPipe, AGY Chat Keeper, and YouTube Trend Radar

## Job Search AutoPipe Airflow Pipeline and Claude API Tailoring
Built a 5-stage Dockerised Apache Airflow pipeline (PostgreSQL, dbt Core, Great Expectations) ingesting roles across six job-board sources, scoring each posting on 10 weighted criteria, and sending a ranked Telegram digest daily at 07:00. Integrated the Claude Python SDK to generate job-specific cover letters (with a deterministic template fallback) and AI-scored bullet selection from a 47-bullet STAR story bank.

## AWS eu-west-2 Deployment Captured in Terraform
Deployed Job Search AutoPipe to AWS in the London region (eu-west-2): Apache Airflow and the Telegram webhook service run on EC2, PostgreSQL runs on Amazon RDS inside private VPC networking, pipeline artifacts are written to Amazon S3 via a least-privilege IAM role, and all 11 cloud infrastructure resources are managed declaratively in Terraform.

## AGY Chat Keeper Windows Background Daemon and SQLite Recovery
Built AGY Chat Keeper, a self-contained 726-line Python Windows background daemon that protects local IDE and AI-agent chat history, SQLite summary indexes, artifacts, and JSON session state across account switches or sudden data loss. It uses a Win32 single-instance mutex (ctypes), Windows login startup persistence, online-safe SQLite snapshot backups every 3 minutes, append-only vaulting, anomaly detection (triggering auto-restore on account switches or when 10+ or 20%+ chats disappear), pre-restore safety snapshots, schema-aware SQLite index merging, and a simulated disaster-recovery test harness.

## YouTube Trend Radar and Views-Sorted Sampling Bias Study
Built a scheduled daily YouTube trend collector (github.com/Larious/youtube-trend-radar) combining yt-dlp and the YouTube Data API v3 over an SQLite history of 35,000+ videos, covered by 47 automated tests and GitHub Actions CI. Empirical analysis of the collected dataset proved that views-sorted search over-samples breakout winners (65% vs 22% in an unbiased fresh sample).
