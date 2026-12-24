# AGENTS.md

leeai: AI in Lee — float tensors with shapes in their types, a tensor op IR, automatic differentiation,
backends (C/CPU first, MLIR later) and a neural-network library. Roadmap and version table: `doc/roadmap.md`
(Chinese). Lee is not Lean: read `/Users/Shared/ccc/2027/lee/skills/lee/SKILL.md` before writing `.lee`.

- `src/Leeai.lee` imports everything; `src/Leeai/Shape.lee` shapes (`Shape = List Nat`, `numel`, strides);
  `Tensor.lee` `Tensor s` (row-major `Array Float`, shape only in the type) and its operations;
  `Rand.lee` a reproducible PRNG; later `Ir.lee` (op IR + interpreter), `Autograd.lee`, `Nn.lee`, `Optim.lee`.
- Invariant: a `Tensor s` holds exactly `s.numel` floats. Only the constructors in `Tensor.lee` (`ofFn`, `ofArray`
  which pads/truncates) build one; never write `⟨arr⟩` outside `Tensor.lee`.
- Tests: `tests/*.lee` with `-- expect:` lines (`lee test`); `examples/*.lee` (training runs) with `-- expect:`
  lines checked by `test.sh`. Print floats rounded (`Leeai.fmt`) so outputs are stable.
- Run `./test.sh` before each commit (`LEE` defaults to `/Users/Shared/ccc/2027/lee/target/debug/lee`, Lee 1.2 or newer;
  the `lee` on PATH is 0.130 and too old). The debug VM is slow: keep test sizes tiny; use `lee build` for
  anything heavy.
- Never edit the lee repo: write needs into `doc/lee-requests.md` and work around them.
- Machine: 8 GB iMac, no NVIDIA GPU. Ask the user before downloading datasets/weights or installing MLIR/LLVM/GPU
  toolchains. Data goes in `data/` (gitignored).
- Commits: `<area>: <what changed>`, one per version step; mark the version ✅ in the roadmap. Don't push
  without the user's OK.

## Lee quirks met so far

- A `def` whose body is a function type alias must be `abbrev` (`abbrev G α := St → α × St`), or the
  elaborator will not see through it.
- `Id` is not reducible: return `pure x`, not `x`, from an `Id` function.
- A function used in `decide` (e.g. `Shape.numel` in a `reshape` proof) must be `@[reducible]`.
