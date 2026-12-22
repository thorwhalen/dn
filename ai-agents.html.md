# For AI agents

`dn` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `dn-repair`

Clean up and repair markdown text. Use when the user has messy markdown with broken links, ChatGPT citation artifacts, empty links, multi-line links, or double newlines. Triggers on “clean markdown”, “fix markdown”, “repair markdown”, “remove chatgpt links”, “fix broken links”.

```bash
gh skill install thorwhalen/dn dn-repair --agent claude-code
```

Source: [`dn/data/skills/dn-repair`](https://github.com/thorwhalen/dn/tree/HEAD/dn/data/skills/dn-repair) (bundled with the pip package).

The bundled skills are also on disk after `pip install dn`, under the package’s `data/skills/` directory; link them into an agent without network access with `skill link-skills <that directory>`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/dn/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/dn/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`dn.md`](https://thorwhalen.github.io/dn/dn.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/dn/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)
