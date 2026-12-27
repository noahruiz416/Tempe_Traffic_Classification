# Handoff

The current state of this repository, for the next person or agent. [AGENTS.md](AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-27

## State

The model is retrained on the city's current data and served by the API in `service/`.

**The API is not on `main` yet.** It is on `claude/quirky-cerf-mo3bus`. Start from that branch until it is merged.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |
| Serve the model as an API | `claude/quirky-cerf-mo3bus` | Claude Code | The first version is pushed. That session was still working on 2026-12-27, so check the branch for newer commits. No pull request is open. |
| Audit of the model, API and retraining workflow | `claude/sharp-maxwell-ig09au` | Claude Code | Started 2026-12-27, on top of `claude/quirky-cerf-mo3bus`. |

## Next

1. Finish and review `claude/quirky-cerf-mo3bus`, then merge it into `main` if the owner agrees.
2. Decide where the API will run, and add authentication before it is public.

## Good to know

- Layer 5 of the city's data service has a 2026 name but repeats every row of layer 0. Use layer 0 only.
- The model covers only crashes with two units and two known ages, which leaves out single-vehicle crashes.
- The 2022 results are not directly comparable, because that model read UTC times as local time.
- The API has no authentication.

## Log

**2026-12-27, Claude Code, `claude/youthful-allen-b9fidb`.** Added AGENTS.md, this file and a setting that makes Gemini CLI read AGENTS.md, so that different AI tools can share the work. No application code changed. 10 tests passed. Retraining, the live data routes and the Docker image were not tried.
