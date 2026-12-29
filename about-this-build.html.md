# About this build

This documentation was built on **2026-12-29 21:11 UTC** from commit 7dc9d23 on branch main, for **dn 0.0.31** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 7dc9d2304836cfe7ecb220726c493d998a1535bb |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 52614476565                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 7dc9d2304836cfe7ecb220726c493d998a1535bb (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.0.31, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 7dc9d2304836cfe7ecb220726c493d998a1535bb
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
