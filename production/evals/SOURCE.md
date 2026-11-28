# Evaluation source

The `netsphere-eval` directory is a vendored copy of:

- Repository: https://github.com/killy-netsphere/Netsphere-Eval
- Commit: `3ad43c4a550be05d40f443837f2a64fbcbf727d2`
- License: MIT (see `netsphere-eval/LICENSE`)

The production wrapper forces `PYTHONUTF8=1` because the upstream harness opens transcript files with the platform default encoding.
