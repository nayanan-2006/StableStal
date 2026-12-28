# StableSal | Code Trio | SIC AI Hackathon

Build a lightweight recurrent video saliency model for mobile portrait reframing, not a generic detector or tracker. Use the [proposal](./round1_proposal_draft.pdf) and [roadmap](./StableSal_Development_Roadmap.docx) as primary sources. Preserve both documents.

- Work only on the explicitly authorized phase. Verify against the [requirements](./docs/PROJECT_REQUIREMENTS.md) and update the sole [progress tracker](./PROJECT_PROGRESS.md). Never start the next phase automatically.
- Execute routine authorized work independently; ask before destructive operations, major scope changes or paid services.
- Preserve official pretrained UNISAL unchanged as an independently runnable control. Prefer pretrained components. Write modular, readable, independently testable Python; avoid needless changes to verified modules or duplicate documentation.
- Partition original videos before deriving clips, stitches or caches. Tune only on validation. Document provenance, licenses, splits and limitations. Never fabricate data, gains, benchmarks or test outcomes.
- Keep teacher inference, RAFT and SAM 2 offline. Distinguish mobile targets from measurements and desktop profiling from phone results. Report negative results and missing comparisons explicitly.

- Execution cadence: morning verify overnight evidence; daytime implement, debug and run bounded pilots; evening validate non-interactive commands; overnight run expensive resumable work; verify next morning. Future expensive scripts require preflight checks, checkpoints, persistent progress logs, validated cache reuse, safe resumption and machine-readable summaries.
