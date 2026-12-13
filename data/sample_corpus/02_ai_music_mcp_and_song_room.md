---
doc_id: music-mcp-song-room
doc_type: project_doc
role_tags: [ai_engineering, ai_automation, ai_prompt_eval]
---
# AI Music Production Pipelines and Song Room Audio ML CLI

## Multi-Agent and MCP Workflows for Gilead Sound and Wrestle Till Dawn
Two new AI music channels (Gilead Sound and Wrestle Till Dawn) run on multi-agent and Model Context Protocol (MCP) automation, shipping 6 full 1080p music videos, multi-part 9:16 vertical Shorts, and DistroKid releases. Production workflows executed 730+ live MCP tool calls across two servers: vidIQ MCP (363 calls for keyword research, outlier velocity analysis, viral comment mining, and title scoring) and HeyGen MCP (367 calls for batch asset uploads, Avatar VI image-to-video generation, lip-sync, 1080p upscaling, and async job polling).

## Subagent Fan-Out and Custom Adversarial Character QC Judge
Over 310 subagent executions coordinated parallel keyframe image generation, browser-agent automation across Google Flow, Suno, HeyGen, and DistroKid behind human approval gates, and a custom-defined character-QC judge subagent. The custom judge scored every clip against master portraits on a 5-axis rubric (face match, eyes, visual cleanliness, prompt fit, and motion), iterating failed takes until all 40 of 40 shots passed hard numeric thresholds.

## Song Room Python CUDA Audio Forensics and Mastering CLI
Song Room (song_room) is a modular 10-file, 2,300-line Python CLI built for GPU audio forensics, quality gating, mastering, and forced lyric alignment. It combines PyTorch CUDA HTDemucs vocal stem separation, Resemblyzer speaker-embedding voice-drift analysis, faster-whisper (CTranslate2) GPU transcription for Word Error Rate (WER) and word-level JSON/SRT/ASS subtitle alignment, librosa beat and energy forensics, and 2-pass EBU R128 (-14 LUFS) plus Matchering mastering. Downstream Python scripts assemble 16:9 and 9:16 1080p masters with NVENC h264_nvenc hardware encoding and SHA-256 stem provenance manifests.

## Lip-Sync Model Benchmarking on RTX 3060 Ti and Cloud APIs
Before locking the vocal lip-sync production stack, controlled evaluations compared cloud APIs and local GPU diffusion models on an NVIDIA RTX 3060 Ti: HeyGen Avatar VI (gated on automated mouth-motion checks), BytePlus Dreamina OmniHuman 1.5 Python SDK, local MuseTalk 1.5 FP16, local LatentSync 1.5 and 1.6 (with DeepCache), and Wav2Lip. HeyGen Avatar VI paired with Veo 3.1 and Omni 1.2 Flash was selected for production based on articulation sharpness, reliability, and cost per finished minute.
