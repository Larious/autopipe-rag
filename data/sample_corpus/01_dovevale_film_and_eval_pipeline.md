---
doc_id: dovevale-film-eval
doc_type: project_doc
role_tags: [ai_engineering, ai_automation, ai_prompt_eval]
---
# Dovevale Films - AI Video Pipeline and Multimodal Evaluation

## Resumable Multi-Stage Film Pipeline
The film production studio runs as resumable Python stages covering cast, looks, locations, storyboard, clips, music, and final edit. Each stage logs scores to a persistent state file, retries failed generations up to a take cap, and flags the highest-scoring take for human review. Seven feature-length films (32-57 minutes) have shipped on Dovevale Films alongside military-history and engineering-explainer channels (45+ shipped videos).

## Three-Day New Video API Pipeline and Autonomous Overnight Shoot
A second production pipeline was built on a new video generation API in three days to ship a 32-minute, 446-shot feature film with all 288 dialogue shots verified in lip-sync. The rollout validated test clips first (eyelines, prompt length, and clip length), then ran a pilot, then produced the full film. The overnight shoot ran unattended using Claude Code within defined guardrails: a strict credit cap, a per-shot retake cap, a structured decision log, and a no-publishing approval gate, generating and reviewing 500+ clips and roughly 200 images overnight.

## Hybrid Claude-Gemini Multimodal Review Loop
A Python bridge connects Claude Code to Gemini 4 Neon (Google Antigravity) for automated audio-visual review. Claude Code sends batches of video clips, script dialogue lines, and a 16-rule rubric; Gemini 4 Neon watches and listens to each clip and returns a structured 4-tier JSON verdict (PASS, USABLE, FAIL, or REJECT) so Claude Code automatically queues re-shoots. Across three feature films and music-video batches, this pipeline completed 2,876 automated clip reviews and flagged 1,259 takes for re-shoots.

## Calibrated LLM-as-Judge Evaluation and Eyeline Staging Fix
Before trusting automated judges in production, the 16-rule rubric was benchmarked on 49 hand-labelled takes: it caught 32 of 35 known-bad takes (and 5 of 5 dropped dialogue lines) but falsely flagged 5 of 14 good takes, so every flagged clip still receives human review. Separately, three automatic eyeline judges were tested on 24 hand-labelled takes; none reached the 90% accuracy bar (scoring 54%, 58%, and 46%), so eyeline control was moved into deterministic staging rules and all 14 subsequent test clips passed.

## Deterministic Film QC Gates and Model Benchmarking
Fast local quality gates verify every generated clip using ArcFace face matching calibrated on roughly 6,600 faces, Whisper speech-to-text diff checks that fail any missing, extra, or altered word, and right-speaker mouth-activity checks. These deterministic gates reduced clip inspection time from roughly 45 seconds to roughly 9 seconds per take. Model choices are evidence-driven: 18 blind A/B cinematographer benchmarks were executed alongside side-by-side tests across Veo 3.1, Omni 1.2 Flash, HeyGen Avatar VI, Muse, and Grok Imagine. The primary video model was switched three times in five weeks based on benchmark results, and cheaper agent tiers were pinned after an early pilot consumed roughly 2.9M tokens.
