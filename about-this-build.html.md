# About this build

This documentation was built on **2026-12-22 06:12 UTC** from commit 25ea5e2 on branch main, for **dn 0.0.23** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.23) is behind the latest release on PyPI (0.0.24): `pip install dn` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 25ea5e257177563c4198c5527d0a56e0c791ec24 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 50987654415                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 25ea5e257177563c4198c5527d0a56e0c791ec24 (in the history of the built commit) |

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

Latest release: 0.0.24, newer than the documented version (0.0.23).

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 25ea5e257177563c4198c5527d0a56e0c791ec24
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
