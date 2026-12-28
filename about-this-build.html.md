# About this build

This documentation was built on **2026-12-28 06:14 UTC** from commit 39e9113 on branch main, for **dn 0.0.30** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.30) is behind the latest release on PyPI (0.0.31): `pip install dn` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 39e9113b2155c401669c5642c8ffb041c1ba6b02 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 52237506402                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 39e9113b2155c401669c5642c8ffb041c1ba6b02 (in the history of the built commit) |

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

Latest release: 0.0.31, newer than the documented version (0.0.30).

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 39e9113b2155c401669c5642c8ffb041c1ba6b02
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
