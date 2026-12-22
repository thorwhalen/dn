# About this build

This documentation was built on **2026-12-22 21:45 UTC** from commit 294ae41 on branch main, for **dn 0.0.24** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 294ae4112b670635ec9be4d2323c9ebc618c5b8a |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 51177525888                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 294ae4112b670635ec9be4d2323c9ebc618c5b8a (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.0.24, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 294ae4112b670635ec9be4d2323c9ebc618c5b8a
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
