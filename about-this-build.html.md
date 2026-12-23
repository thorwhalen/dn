# About this build

This documentation was built on **2026-12-23 17:43 UTC** from commit d0dd261 on branch main, for **dn 0.0.29** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.29) is behind the latest release on PyPI (0.0.30): `pip install dn` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | d0dd261c75eb65deba0c09a404df689fea020a26 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 51397366773                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | d0dd261c75eb65deba0c09a404df689fea020a26 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #5c5d00                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.0.30, newer than the documented version (0.0.29).

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout d0dd261c75eb65deba0c09a404df689fea020a26
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
