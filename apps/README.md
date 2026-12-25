---
name: apps
description: Generate the documentation's interactive examples and the README's blocks.
meta:
  type: guide
  status: active
---

# Andrey apps

`build_assets.py`, `compare.py`, and `learn.py` write the interactive examples in the
documentation's Examples gallery: the PC replay, Meek's rules, the d-separation explorer, and the
comparison on one dataset. `build_launch.py` writes the README's generated blocks and images.
Notebooks live in `examples/`. None of these ship in the wheel or sdist.

## Compare on one dataset

The gallery's comparison computes Andrey's graphs at build time and reads causal-learn's from
`compare-causal-learn.json`, so the docs build does not need causal-learn. The recording holds the
SHA-256 of the data it was made on; the build refuses it once the dataset changes. Record it again
with causal-learn installed:

```shell
uv run --group docs --with causal-learn==0.1.4.8 python apps/compare.py --record
```

## README benchmark block

Regenerate or check the README's methods and performance blocks. Both modes also fail when the
hand-written pitch does not state the summary's headline and the registry's method count:

```shell
uv run --group docs python apps/build_launch.py --readme
uv run --group docs python apps/build_launch.py --check-readme
```

The README's images are in `.github/readme/`: the package card in both themes, which `--readme`
writes from the method registry and `--check-readme` checks, and the banner, which only `--banner`
re-renders (it needs the docs group's renderer). The README is also the package-index description,
so every link is absolute, and the package build points each image at the release tag on GitHub. The
recording is not linked.

## Checks

```shell
uv run --group docs pytest \
  tests/unit/test_teaching_pages.py \
  tests/unit/test_meek_trace.py tests/unit/test_pc_trace.py tests/unit/test_launch_material.py \
  tests/unit/test_compare_example.py
uv run --group docs python -m pytest docs/test_built_site.py
```
