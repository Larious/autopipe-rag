---
doc_id: glasgowtrader-pipelines
doc_type: project_doc
role_tags: [data_engineering, ai_automation, ai_engineering]
---
# GlasgowTrader Directory ETL and Guarded AI-Agent Layer

## Airflow and PostgreSQL Trade-Directory Pipeline
Built a Python ETL pipeline that discovers, enriches, and publishes trade-business listings from the Google Places API to a live WordPress directory covering 3,400+ listings across 107 Scottish locations and 25+ trades. Scheduled with two Apache Airflow DAGs in Docker Compose (a weekly full refresh and an hourly delta monitor) backed by PostgreSQL staging, SHA-256 change detection, a Redis cache, and Slack failure alerts.

## Scoped Claude Code Subagents with Single-Use Approval Hooks
Added an AI-agent automation layer comprising four scoped Claude Code subagents protected by deterministic hook guardrails. The hooks block any live WordPress mutation, shell command, or MCP write action unless a single-use human approval token is presented. The guardrail enforcement layer is verified by 47 automated test cases.

## Six-Agent Budget-Capped SEO Workflow
Designed a six-agent SEO content workflow (one Claude Opus lead coordinating five Claude Sonnet specialists) that queries SEMrush once per cycle to stay strictly within a 50,000-unit monthly API budget. Agents operate under a minimal-permission WordPress account that can only create drafts and cannot publish live pages.
