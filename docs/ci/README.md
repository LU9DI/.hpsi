# CI — manual installation (1 step)

The GitHub app used by the automation does not have Workflows permission, so pushing `.github/workflows/*` returns 403. The ready-made workflow sits alongside it, in `docs/ci/tests.yml` (outside `.github/workflows`, which is why it could be committed).

## Single step (Lucas, via the GitHub web UI)

1. Open file creation already on this PR's branch (`experiment/alloc81-83`):
   https://github.com/LU9DI/.hpsi/new/experiment/alloc81-83?filename=.github%2Fworkflows%2Ftests.yml
   (if the name is not prefilled: Add file → Create new file and type the exact path `.github/workflows/tests.yml`)
2. Paste the exact contents of `docs/ci/tests.yml` from this branch and click **Commit changes** (direct commit to branch `experiment/alloc81-83`).

Exact destination: `.github/workflows/tests.yml`

## What CI runs

- `pip install "numpy>=1.26,<3" "cryptography>=51,<52"` (Python 3.12, ubuntu-latest; cryptography is the pinned ML-DSA backend so the provenance tests run without skips)
- Exact command: `python -m unittest discover -s tests`

## Check afterwards

- The repo's **Actions** tab: the `tests` workflow triggered on push; and on PR #120, the `unittest` check appears.
- If it goes red, open the log of the `python -m unittest discover -s tests` step — a test failure is a real result; do not declare CI green without the check passing.
- Once installed, `docs/ci/` can be removed in a future commit (optional).

Note: local execution was authorized by Lucas and runs on this branch (`python3 -m unittest discover -s tests`, results in the gate records in `docs/decisions/`); that is not green CI — the workflow has not yet been installed on GitHub (push 403) and no Actions check has passed.
