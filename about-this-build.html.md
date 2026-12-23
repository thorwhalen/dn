# About this build

This documentation was built on **2026-12-23 11:07 UTC** from commit 01099cd on branch main, for **dn 0.0.27** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 01099cda6dd6514477e476e84ba6b8ef6f7adfd6 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 51316683133                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 01099cda6dd6514477e476e84ba6b8ef6f7adfd6 (in the history of the built commit) |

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

Latest release: 0.0.27, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 01099cda6dd6514477e476e84ba6b8ef6f7adfd6
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
