# pSierra — Claude Code instructions

All project rules, commands, the package map and the verification rules are in `AGENTS.md`:

@AGENTS.md

## Claude-specific notes

- **Memory:** read `.agents/OPINION.md` and `.agents/PLAN.md` when starting a milestone and update them afterwards. They are not imported here because they are long.
- **Subagents:** the four roles in `AGENTS.md` §7 are Claude Code subagents in `.claude/agents/` (`manager`, `developer`, `tester`, `teacher`). For small changes, work directly. For a new physics kernel or a bug fix whose correctness matters, run `tester` after the implementation so the tests are not written by the code's author.
- **Contact history:** the current `psierra.contact` package was called "contact v2" during development; older logs and git history use that name.
