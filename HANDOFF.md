# Handoff

The current state of this repository, for the next person or agent. [AGENTS.md](AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-27

## State

The model is retrained on the city's current data and served by the API in `service/`. The API can require a key, a workflow retrains the model on the 28th of each month, and another runs the tests and the Docker build on every push.

However, none of this is on `main` yet. `claude/sharp-maxwell-ig09au` holds everything, including `claude/quirky-cerf-mo3bus` with the API and the retraining workflow. Start from it until it is merged. GitHub runs the scheduled retraining only once it is on `main`.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |

Nothing is in progress.

## Next

1. The owner reviews `claude/sharp-maxwell-ig09au` and merges it into `main` if they agree.
2. The owner decides where the API will run. Set `API_KEY` there.
3. After the merge, start the `Retrain` workflow once by hand. This is needed because its last step pushes with the workflow's token, which could not be tried from a branch.
4. The owner decides whether to change the training recipe. It keeps only 126 of the 45,795 nonfatal crashes, so results vary with the random choice. In a test, averaging ten models gave a ROC AUC of 0.87 on crashes from 2021 on, against 0.84 to 0.88 for single ones. Calibrating the probabilities, which run low, would fit in the same change.

## Good to know

- Layer 5 of the city's data service has a 2026 name but repeats every row of layer 0. Use layer 0 only.
- On 2026-12-27 the newest report in the city's data was from 2026-05-01, so "live" crashes can be months old.
- The model covers only crashes with two units and two known ages, which leaves out single-vehicle crashes. It covers 126 of the city's 181 fatal crashes.
- The city renamed several codes around 2018 and 2019, such as `Intersection Related Non Interchange` to `Intersection Related 206`. Because of this, the model treats the old and new names as different.
- The 2022 results are not directly comparable, because that model read UTC times as local time.
- The saved 2022 model scores a recall of 0.77 on the saved 2022 test files, not the 0.90 in the model card. The test split was random, and it was probably drawn again after the model was described, though this is hard to tell from the files.
- If one covered crash has a severity that contradicts its fatality count, every retraining stops until the city corrects it or somebody runs `python -m service.train --force` and commits the result. None of the 59,094 crashes did on 2026-12-27.
- `/predict` reads a `DateTime` number as UTC, but the city's own numbers from 2025 on hold Arizona time. Send the time as text instead.
- `requirements.txt` allows Starlette 0.38, where `request.url.path` depends on the Host header. Never use it for an access check.

## Log

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Reviewed the branch. The retraining now tries a failed download three times, because the city may update its data in the middle of one. If the severity and the fatality count disagree, the error names the crashes. `/live/recent` no longer answers 500 when a covered crash has no severity, and the model card now gives one consistent range for the repeated test on crashes from 2021 on. The cross-validation and later-crash metrics were reproduced with separate code. 60 tests passed, also with FastAPI 0.115.0 and Starlette 0.38.6.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Added WRITING_STYLE.md, and revised the 2026 text in the README, the model card and this file to follow the owner's voice. No facts, numbers or code changed, and the owner's 2022 text is untouched. 55 tests passed.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Audited the model, the API and the retraining. Added the optional API key, input checks, a cache and clear errors for live data, a check for partial downloads, more reasons to refuse a new model, and uncertainty figures. The published metrics reproduced exactly and `model.cbm` is unchanged. 55 tests passed locally, also with FastAPI 0.115.0 and Starlette 0.38.6, and the tests and Docker build passed on GitHub. With a city service that hangs, `/health` now answers at once, and it stays open behind `uvicorn --root-path`. The training and commit steps of the retraining workflow were rehearsed against a local copy of the repository. The workflow itself has never run on GitHub.

**2026-12-27, Claude Code, `claude/youthful-allen-b9fidb`.** Added AGENTS.md, this file and a setting that makes Gemini CLI read AGENTS.md, so that different AI tools can share the work. No application code changed. 10 tests passed. Retraining, the live data routes and the Docker image were not tried.
