# Archived Dion snapshot provenance

This directory vendors the Python source closure of the archived Dion package used by the AR-to-Diff project.

- Original server source: `/home/anastrasd/research/training-lab/src/effective-muon-etc/src/optim/sota_opt/dion/`
- Copied package: `third_party/archived_dion/dion/`
- Canonical optimizer class: `dion/muon.py::Muon`
- Project name: **Dion Muon** (`dion_muon` in configuration)
- Related official upstream: `https://github.com/microsoft/dion`
- Exact upstream equivalence: `not_verified`
- Archive Git metadata: unavailable

The package's public `dion.Muon` import eagerly imports the package modules listed in `dion/__init__.py`. The minimal byte-identical Python closure is therefore all 11 `.py` files in that directory. The notebook `muon_coefs_flops.ipynb`, the rest of effective-muon, datasets, scripts, runs, and unrelated optimizer directories were not copied.

`SHA256SUMS` records hashes relative to this directory. Every copied `.py` file was checked with both `cmp` and SHA256 against the original server source. Integration behavior lives in `veomni/optim/dion_muon.py`; the vendored algorithm files are not modified.

The archived package imports its Triton module eagerly even when `use_triton=False`, and Triton's decorators require an active GPU driver. The external adapter supplies a fail-closed stub for that unused module when selecting the canonical non-Triton Jordan backend. It does not replace the Muon update, Jordan orthogonalization, AdamW fallback, state, or distributed code. Triton runtime validation remains `GPU_PENDING`.
