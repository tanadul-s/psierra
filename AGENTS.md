# pSierra — Instructions for Codex

Read `CLAUDE.md` completely before doing anything: it holds all project rules, and they apply to you. This file only lists what differs.

- You usually take over when a Claude Code session has run out. First read `.claude/memory/PLAN.md` and look at `git status` and `git diff` for unfinished work, and tell the user what you found. Both tools share `.claude/memory/`.
- The Claude Code hooks and permission prompts do not run for you. Run `uv run ruff format` on the Python files you change, and ask the user before `git stash`, `restore`, `checkout`, `reset --hard` or `clean`.
- The `tester` subagent is defined in `.codex/agents/tester.toml`.
