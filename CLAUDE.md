# pSierra — Project Rules

Rules for everyone working in this repository, human or AI. Codex reads this file through `AGENTS.md`.

## 1. Project

`pSierra` is a 3D finite element engine in Python for biomechanics: medical digital twins and surgical navigation (brain shift, vessels, tool–tissue contact). Two goals shape most decisions: reduced models that run in real time (30 Hz for display, up to 1000 Hz for haptics) without losing the physics, and code that also teaches FEM, contact and model reduction.

Not implemented, although names or dependencies may suggest it: GPU (`cupy` is unused), poroelasticity, explicit dynamics, hexahedra. The roadmap is in `.claude/memory/PLAN.md`.

## 2. Engineering

### 2.1 Environment

Use `uv` for everything (`uv run`, `uv add`), never bare `pip`, so that `uv.lock` stays correct. Development tools go in `[dependency-groups] dev`.

### 2.2 Code

- Everything composes in one direction: parameters → material → element → domain → analysis → export. Keep each step an independent object without hidden side effects, so that users can swap one part.
- Stateful logic lives in classes; stateless helpers may be functions in `utility/` and `boundary/selector.py`. Prefer composition to inheritance: inherited kernels have caused silent errors here (OPINION §5).
- Annotate all signatures. Use `dataclasses` or `pydantic` for parameters and results.
- Textbook single-letter names (K, B, F, J, Φ) are welcome in kernels, with a comment giving the meaning.
- `compute_*` does not change state, `solve_*` iterates to a solution, `update_*` changes state in place. Exception: a constitutive update writes a trial history that `commit_state` accepts or `revert_state` discards.
- Name pairs: `project`/`reconstruct` for reduced coordinates, `reduce`/`expand` for matrices and DOFs, `install`/`uninstall`.
- When something is renamed or replaced, update every caller, test, example and document in the same change and delete the old version. No aliases or compatibility paths: nobody depends on them.
- A hook runs `ruff format` after each edit. Run `uv run ruff check` on the files you changed.

### 2.3 Units: mm–g–s

| Quantity | Unit | Typical values |
| :--- | :--- | :--- |
| Force | g·mm/s² = µN | |
| Stress, Young's modulus | g/(mm·s²) = Pa | brain 2500–3000, silicone 21000, aluminium 70e9 |
| Density | g/mm³ | tissue 1040e-6, silicone 1100e-6, water/CSF 1000e-6 |
| Gravity | mm/s² | 9810 |
| Energy | g·mm²/s² = nJ | |

Do not mix in N–mm–MPa–tonne: its tiny numbers have hidden factor-1000 errors. Label printed forces.

### 2.4 Verification rules

An audit of the old contact code found that several logged claims were false (OPINION §9). These rules prevent that.

1. **No unverified claims.** Docstrings and docs say "exact", "conserves", "guarantees" or "positive semi-definite" only if a test checks it. Otherwise state the limitation. A log entry is not evidence.
2. **Finite differences for every new kernel.** Gradient and Hessian match central differences, relative error < 1e-5 on a smooth branch. Check every domain and element combination, not only the element.
3. **Momentum balance for contact**, linear and angular, including partial overlap and edge/vertex cases.
4. **No example-specific tuning in the library.** Defaults are dimensionless or scale with mesh size and stiffness. Special values go in the example, with the reason beside them.
5. **Do not hide divergence.** Do not accept residual growth, clip multipliers, loosen tolerances or silence warnings to make a run finish. Find the cause or report it as unresolved.
6. **Report honestly.** Show the output of failed tests and unconverged runs. "Ran to completion" does not mean "correct".

### 2.5 Git and data

- The user stages and commits. Commit only when asked.
- The working tree often holds the only copy of uncommitted work. To compare with an older version, export it to a scratch folder (`git archive HEAD src | tar -x -C <scratch>`, then run with `PYTHONPATH=<scratch>/src`) instead of using stash, checkout or restore.
- `data/` is not in git. Scans, segmentations, CAD files and meshes there cannot be recovered: do not change or delete them unless asked. Only `data/*/mor/` is generated.

## 3. Examples

Scripts in `examples/` are templates that users copy. Follow the six printed stages of `examples/02_linear_static/0201_beam.py`.

- Load soft tissue with gravity or pressure patches, also for training snapshots. Single-node forces give singular displacements.
- After changing an example, run it, check convergence, and look at rendered images of the result. Past errors were visible at once although the numbers looked plausible: spikes, a brain passing through the skull. Some examples have tests: run those too.

## 4. Docstrings, docs and course

Three kinds of text with different purposes. Do not mix them; link between them instead.

- **Docstrings**: public classes and kernels state the governing equation, symbols with shapes and units, how the computation is accelerated, and a reference with chapter or section.
- **`docs/`** is the reference and usage guide, for people and AI who need to look something up quickly: what a part does, its equations, how to call it, its options and limits, and links to the code and an example. Keep it short and easy to scan. Use the same symbols as the docstrings.
- **`course/`** teaches the user FEM through this package, from the physics to the hardware. Read it in order. It never has to be read to use the package.

In all three, describe what the code does, and mark where it differs from the textbook or has no test.

Course lessons follow these levels: continuum physics → discretized physics → computed physics (solvers, time, contact) → accelerated physics (reduction) → computer techniques (sparsity, vectorization, memory, threads) → data handling.

- Introduce each technique by the problem that forces it: what goes wrong without it, what causes that, the idea, then the derivation without skipped steps, and finally its cost and limits.
- Define a symbol or term before using it. Show a small case with numbers that can be followed by hand before the general form.
- Each lesson has a script beside it that uses `psierra` and prints every computed number quoted in the text. Include an experiment that makes the technique fail, and end with a few questions with answers.

## 5. Commands and memory

- One test file: `uv run pytest tests/test_<name>.py -n auto`
- Full suite, about 10 minutes: `uv run pytest -n auto`
- Wall-clock tests, skipped under `-n`: `uv run pytest -m timing`
- Example: `uv run python examples/<group>/<script>.py` (interactive ones accept `--headless`)

`.claude/memory/` holds `PLAN.md` (open work), `OPINION.md` (lessons and decisions), `contracts/` (designs of tasks that are not finished) and `archive/` (finished work). Read PLAN and OPINION before starting a task. When it is done, update them and move finished items to the archive.

Work is organized as **Loop → Task → Step** (PLAN §2): a loop is a large goal, a task is one feature in it (`Task 3.6`), a step is a part of a task that is finished and tested on its own. Do not say "phase". PLAN §1 says where we are: update it when a step starts or ends, and name the task and step in reports.

## 6. Working together

**The user is part of the development loop.** They decide on physics and design, and want to know what is being done.

- Before starting, say in a few sentences what you will change and why. During long work, report when a new part starts, the approach changes, or something slow is launched.
- Do what was asked. If you find another problem that touches physics, correctness, results, the way users call the code, speed or computational complexity, do not fix it. Report what is wrong, its effect, the options and your recommendation, then wait. If it blocks the task, ask right away. This also holds for changes to an approved contract.
- Without asking, fix only typos, broken links, stale comments and lint, and list them in the report. Errors in code you just wrote for the task are part of the task.
- Explain decisions in plain words, in the language the user wrote in: what happens now, what each option changes, what you recommend. Files stay in English.

**Order of a feature:** contract → user approval → start signal → code → tests → fixes → docs → delete the contract.

- **Contract** for a feature, kernel or large refactor: `.claude/memory/contracts/<feature>.md`. Sections: goals and non-goals, measurements, user interface, design (equations, interfaces with shapes and units), traps, verification targets with justified tolerances, steps, decisions. Approval is not the start signal; wait until the user says to begin.
- **A contract is temporary.** When its task is done, move what is still useful to `docs/` (design, limits, measurements), docstrings, and OPINION (decisions, lessons), then delete it; git keeps it. Code, tests, examples and docs therefore cite `docs/`, never a contract. Exception until Task 3.12 is done: `contact.md`.
- **Performance work**: measure first and fix the largest cost. Keep a change only if it is clearly faster and the results are the same. Show both timings.
- **Tests while working**: only the ones related to the change. Run the full suite once at the end of a step, and do not repeat passing runs.
- **Independent tests**: after writing a new kernel, a solver, time-integration, material-history or reduced-model change, or a bug fix where correctness matters, start the `tester` subagent. An author who misreads an equation tends to repeat the mistake in the test, so give it a fresh context (not a fork), the contract and the changed files, but not your derivation or expected numbers.
- Do not edit or loosen the tester's tests to make them pass. If one looks wrong, tell the tester why; if you still disagree, ask the user. After two rounds of fixes, stop and report what is still open.
- Small changes need neither contract nor tester.
