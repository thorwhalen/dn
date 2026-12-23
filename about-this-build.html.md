# About this build

This documentation was built on **2026-12-23 11:05 UTC** from commit 3906b01 on branch main, for **dn 0.0.26** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 3906b01f7aae1484ae1ed6318930270e8770c303 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 51316220221                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 3906b01f7aae1484ae1ed6318930270e8770c303 (in the history of the built commit) |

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

Latest release: 0.0.26, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 3906b01f7aae1484ae1ed6318930270e8770c303
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
