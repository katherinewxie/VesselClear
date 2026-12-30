# How this project was started with a coding agent

These are the original instructions, kept as a record. The paths in them describe the project at that time: `prompts/` and `reference/` are now `prompts/` and `prototypes/` in this folder, and the reports are in `docs/earlier_reports`.

## Start on the server
1. Copy this `vesselclear/` folder to the server.
2. Put the six TIFFs and six SWCs in `vesselclear/data/raw/`.
3. Start Claude Code (or another coding agent) inside `vesselclear/` and enter:

   > Read prompts/00_CONTEXT.md, then carry out prompts/01_TEST_VESSELFM.md. Stop when it says STOP.

4. Review `reports/phase1_report.md`. If more work is needed, enter:

   > Read prompts/00_CONTEXT.md and reports/phase1_report.md, then carry out prompts/02_DEVELOP_TRACER.md. Stop when it says STOP.

Phase 2 needs a person to correct labels in small image blocks, because the existing traces are incomplete.
