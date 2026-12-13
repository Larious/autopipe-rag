---
doc_id: africa-pulse-dataforge
doc_type: project_doc
role_tags: [data_engineering]
---
# Africa Pulse Urban-Data Warehouse and Dataforge Smart-Meter Validation (10Alytics)

## Africa Pulse ClickHouse Warehouse and Data Contracts
Built Africa Pulse, a capstone urban-data warehouse on ClickHouse covering Lagos, Abuja, and Cape Town. Modelled 4 ClickHouse databases and 16 tables (2 control, 3 dimensions, 6 facts, 1 quality, and 4 marts), backed by 6 written data contracts, 8 formal metric definitions, and 8 named quality rules. Code quality and tests are enforced with Ruff and pytest in GitHub Actions on every push to main.

## SHA-256 Immutable Raw JSON Storage and Idempotent Reruns
Engineered Python connectors for five external data sources: TomTom traffic, Open-Meteo weather and air quality, exchange rates, World Bank indicators, and commercial data. Every raw API response is persisted under a path derived from its SHA-256 checksum so raw storage is immutable and duplicate payloads collapse automatically. Fixed observation keys keep pipeline reruns idempotent, while failed runs are retained for auditability.

## Explicit Quality Gates and Honest Unavailable Reporting
Rather than interpolating missing traffic feeds for Lagos and Abuja when upstream providers failed, the platform publishes city scores as "unavailable" whenever quality gates do not pass: 80% weighted source coverage, 7 days of exchange rates, and 28 days of historical depth. Delivered both a live operations dashboard and a clearly labelled simulated demo dashboard.

## Dataforge Smart-Meter Validation and Composite-Key Duplicate Fix
Built a single-run Python validation pipeline over 4 regional CSV extracts (2,400 rows each; 9,600 hourly readings across 400 smart meters). The pipeline flagged 171 invalid records (98.2% clean) and 86 high-consumption meters while emitting JSON and CSV regional summaries. Diagnosed and fixed a defective duplicate check that had falsely flagged all 400 meters (since each meter emits 24 hourly rows per day); keying deduplication on the composite pair (meter_id, timestamp) revealed 0 true duplicates.
