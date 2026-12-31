# AGENTS.md

leeai: AI in Lee — float tensors with shapes in their types, a tensor op IR, automatic differentiation,
backends (C/CPU first, MLIR later) and a neural-network library. Roadmap and version table: `doc/roadmap.md`
(Chinese). Lee is not Lean: read `/Users/Shared/ccc/2027/lee/skills/lee/SKILL.md` before writing `.lee`.

- `src/Leeai.lee` imports everything; `src/Leeai/Shape.lee` shapes (`Shape = List Nat`, `numel`, strides);
  `Tensor.lee` `Tensor s` (row-major `Array Float`, shape only in the type) and its operations;
  `NdArray.lee` NumPy-style extras (`linspace`, `eye`, `concat`, `slice`, masks, `select`, `sort`, `cov`, …);
  `Linalg.lee` (`det`, `solve`, `inv`, `lu`, `cholesky`, `qr`, `eigh`, `svd`, `eigvals`, `lstsq`, `pinv`; numpy names);
  `Numerics.lee` (`Cx`, `fft`, `convolve`, `trapezoid`, `simpson`, `polyfit`, `interp`, `cdist`, `Csr` sparse);
  `Rand.lee` a reproducible PRNG; `Ir.lee` the op IR (`Op`, `Node`), `Op.eval` (reference semantics) and
  `Op.vjp` (reverse rules); `Autograd.lee` the tracing tape (`G` monad, `V s` nodes, `backward`, `gradError`).
  A new op needs: a kernel in `Tensor.lee`, `Op` constructor + `eval` + `vjp` in `Ir.lee`, a `V.*` wrapper, and a
  line in `tests/grad.lee`; also `Op.jvp` and a wrapper in `Ops.lee` (`tests/forward.lee`).
- `Exact.lee` (`Exact/Tensor`, `TensorAD`, `Nn`): taken over from Lee's `Std.Tensor`/`TensorAD`/`Nn` (frozen in Lee);
  inductive `Vec α n`, `Matrix α m n`, `Tensor α [dims]` over any scalar, integer AD, fixed-point layers, in namespace
  `Leeai.Exact` (no clash with Lee's top-level copies). `tests/reject/*.lee` start with `-- error: …` and must fail.
- `Ops.lee`: `TensorOps m T` (instances `Id Tensor` = eval, `Id Dual` = forward, `G V` = reverse); generic
  functions are wrapped as `ScalarFn s` (`⟨f⟩`) and run with `.eval`, `.jvp`, `.grad`.
- Layout: core modules in `src/Leeai/`; packages in folders with an umbrella module each: `Nn/` (`Leeai.Nn`),
  `RStat/`, `Plot/`, `Ml/`, `World/`, `Exact/` (see `doc/roadmap.md`, 套件). nn keeps namespace `Leeai`; the others use
  `Leeai.RStat`, `Leeai.Plot`, `Leeai.Ml`, `Leeai.World`, `Leeai.Exact`. rstat follows R's API (names, arguments, output).
- `Nn/Layers.lee`: `Store` of parameters, handles `P s` (a training tape starts with every parameter as a leaf, so
  parameter k is node k: `p.v`), `Init` monad for building models, `Linear`, `Conv2d`, `LeNet`, `mseLoss`, `crossEntropy`,
  `lossAndGrad`, `forwardWith`; `Nn/Optim.lee`: SGD/Adam/AdamW, `Schedule`, `clipGradNorm`.
- `Data.lee`: `readBytes`/`writeBytes` (`IO.FS.readBinFile`/`writeBinFile`), `readBytesAt` (a range: `readBinFileRange`), IDX/MNIST `Dataset`,
  batches; `Nn/Safetensors.lee`: read F32/F64/F16/BF16, write F32/F64, `Store.save`/`load`;
  `Nn/Pt.lee`: PyTorch `.pt` state dicts (zip through `Std.Zip` — never write zip code in leeai, ask Lee — and a small
  pickle writer/reader), `Store.savePt`/`loadPt` (`…Named` with state-dict names); `tests/data/torch.pt` is from torch. MNIST:
  `scripts/get-mnist.sh` → `data/mnist` (gitignored); examples using it start with `-- needs: data/mnist`.
- `Mlir.lee`: `Mlir.emit tp outs` (a tape → `@graph` in linalg/tensor/arith/math + `@main` with the values as
  `dense` constants, printing results as i64 bits), `Mlir.run`/`maxDiff` (mlir-opt + mlir-runner from
  `LEEAI_MLIR_BIN`, default `/opt/homebrew/opt/llvm/bin`, LLVM 22). A new op needs a `nodeLines` case and a line in
  `tests/mlir.lee`. `Mlir.Target` (`cpu` f64 default, `f32`, `mps`; `LEEAI_TARGET`, or `runOn`/`trainOn`/`forwardOn`):
  `retarget` rewrites the f64 text line by line; `mps` replaces each `linalg.matmul` (marked by a `// leeai.matmul`
  comment line) with a call into `runtime/mps/leeai_mps.m`, built by `/usr/bin/clang` into `build/` (`tests/mps.lee`).
  Every SSA name inside a node starts with `%n{i}`: give each helper its own suffix.
  `gradNodes loss wrt` (Autograd) appends the backward pass as IR (with the `…Back` ops; `tests/gradir.lee`).
  `Nn/Train.lee`: `Mlir.train` compiles a whole training run (batches from an `IntData`, forward, backward, the
  optimizer, an `scf.for` over the steps) to one program; `Mlir.forward` evaluates a model through MLIR. `IntData` can hold token sequences (`xVocab`, `yLen`,
  padding labels ≥ `classes`) for `crossEntropyMasked`. Trace for
  compiling on `Store.recordTape` (nodes only, no values computed).
- `World/`: `CartPole`, `FrozenLake` (pure), `Env` (`make`, `Handle` with `IO.Ref` and a render mode, `makeHandle`,
  JSON frames, `rollout`), `Agents` (Q-learning), `Pg` (REINFORCE, PPO on nn), `Gym` (closed loop: `Gym.make` → `GymEnv`,
  native or through `scripts/gym_bridge.py` over TCP, since Lee has no pipes to a child (lee-requests #13); open-loop
  `replay`), `WebAnim` (`render_mode=human`: page + `Std.WebSocket` animation, `viewerMain`), `Cli` (`Std.Args` with
  leanai's conventions), `Ppo` (`world_ppo`: discrete/continuous, checkpoints, `gradCheck`). Examples `world_*.lee`;
  test.sh's `-- args:` and `-- leeai: expect-subset` markers serve them.
- `Opt/` (namespace `Leeai.Opt`): gradient methods (`gradAD` from autograd), hill climbing, annealing, GA, LP, MILP.
- `Graph/` (namespace `Leeai.Graph`, networkx-like): `Basic`, `Algorithms`, `Proofs` (path certificates).
- `Sym/` (namespace `Leeai.Sym`, sympy-like): `Q` rationals, `Expr` with `norm` (canonical form; prints like sympy's
  `str`), `Calculus` (`expand`, `diff`, `integrate`, `solve`, `linsolve`, `series`, `limit`, `latex`). `expand` must not
  go through `norm` on products of sums (norm folds `(x+1)*(x+1)` back into a power): use `distribute`.
- `Cpu.lee` (not in the umbrella; import `Leeai.Cpu`): `Cpu.emit`/`run`/`maxDiff`/`runStats` compile a tape to one C
  program (f64, bit-identical to the interpreter: keep each kernel's summation order and `-ffp-contract=off`); a new op
  needs a kernel case there and a line in `tests/cpu.lee`. `lee build -o build/X` writes `build/X.c`: give generated
  files another base name.
- `Metal.lee` (not in the umbrella; import `Leeai.Metal`): `Metal.emit`/`run`/`maxDiff` run a tape on the GPU with
  generated MSL (one kernel per node, one thread per output element, f32) through `runtime/metal/leeai_metal.m`
  (built by `/usr/bin/clang` into `build/`); a new op needs a kernel case there and a line in `tests/metal.lee`.
  Bulk floats go to the host as binary f64 (`toString` on many floats is slow).
- `Anim/` (namespace `Leeai.Anim`, manim-like): `Core` (objects, clips, `Scene` builder), `Sample` (state at time t,
  morphs), `Svg` (`renderFrameSvg`, SMIL `renderSvg`, `writeFrames`).
- `Plot/` (namespace `Leeai.Plot`, R base graphics): options structures give R's optional arguments (`{}` = defaults);
  `renderSvg`, `saveSvg`, `saveHtml` (interactive, offline), `showPlots` (`Std.Http`).
- Invariant: a `Tensor s` holds exactly `s.numel` floats. Only the constructors in `Tensor.lee` (`ofFn`, `ofArray`
  which pads/truncates) build one; never write `⟨arr⟩` outside `Tensor.lee` (`Ir.T` in `Ir.lee` is the one exception: node values have the node's size).
- Tests: `tests/*.lee` with `-- expect:` lines (`lee test`, VM); `examples/*.lee` (training runs) are built
  natively by `test.sh` and must print their `-- expect:` lines (the spiral example takes ~30 s native, far
  longer on the debug VM). Print floats rounded (`Leeai.fmt`) so outputs are stable.
- v1.0 (2026-12-26): everything through v0.33 is done. The library also checks under Lee 2.0 and 2.1 (`LEE=…/lee`); keep it
  working on both 1.4.x and 2.0 (2.0's `rw` no longer closes goals by unfolding: add ` <;> rfl` if one fails, as `lee/scripts/fixrw.py --both` does; 2.1: a theorem takes only the `variable`s its statement mentions).
- Run `./test.sh` before each commit (`LEE` defaults to `lee` on PATH: the released Lee 1.4.14 (tested), installed with
  `cargo install lee` (crates.io); `LEE=…/lee/target/debug/lee` tries the
  newest unreleased Lee, whose debug VM is much slower). Keep test sizes tiny; use `lee build` for anything heavy.
- Memory (8 GB, the user's machine froze once): run heavy commands under `scripts/memcap.sh MB cmd…` (kills the
  process tree above MB; `MEMCAP_REPORT=1` prints the peak); `test.sh` caps every step at `LEEAI_MEM_MB` (3000) and runs
  `lee test -j 2`. Never run several heavy jobs (training examples, test suites, sub-agents running `lee test`) at once.
  MLIR training embeds the data as text constants: keep it to a few million numbers (`examples/resnet.lee`: 500
  CIFAR images, peak 1.5 GB).
- Never edit the lee repo: write needs into `doc/lee-requests.md` and work around them.
- Machine: 8 GB iMac, no NVIDIA GPU. Datasets and weights may be downloaded without asking (user, 2026-12-25);
  ask before installing MLIR/LLVM/GPU toolchains. Data goes in `data/` (gitignored).
- Commits: `<area>: <what changed>`, one per version step; mark the version ✅ in the roadmap, then push (user, 2026-12-25: "每版完成都 commit + push").

## Lee quirks met so far

- A `def` whose body is a function type alias must be `abbrev` (`abbrev G α := St → α × St`), or the
  elaborator will not see through it.
- `Id` is not reducible: return `pure x`, not `x`, from an `Id` function.
- `open V` inside `open Leeai` does not open `Leeai.V`: write `open Leeai.V`.
- The unifier does not invert `convOut h ?k …`: pass `(kh := …)` explicitly when only the output shape is known.
- With an abstract `T : Shape → Type`, the unifier cannot read shapes back from `T s` (T is not known to be
  injective): ascribe `let y : T [..] ← …` and pass shape implicits (`(s := …)`, `(n := …)`) in generic code.
- Lee is strict: a `let` in a `match`-heavy function is computed for every branch; wrap per-branch work in
  `fun (_ : Unit) => …`.
- Shape functions in result types must be `@[reducible]` and structurally recursive (`Shape.select`, not
  `List.map`), or unification fails.
- `⟨← a, ← b⟩` is not accepted in `do`: bind each with `let` first.
- In `def A.f`, a call `B.f` (same last name) resolves to `A.f` itself: avoid such names (`Safetensors.decode`).
- `throw` in an `Except` `do` cannot infer its type: write `(Except.error e : Except String Unit)`; `IO` has no
  `throw`: use `die`.
- Interpolated strings: no string literals inside `{…}` (use a helper), `\{` fails after some interpolations
  (use `{lb}`); no local functions `let f (x : T) := …` (write `let f := fun (x : T) => …`).
- Long strings: `acc ++ x` is in place (linear) when `acc` is the only reference (a fold's accumulator); `Mlir.joinA`
  joins that way. Never build a huge `List Char` (or other multi-million-element list): the runtime frees it
  recursively and overflows its stack (Bus error in `lee_free_shell`; lee-requests #12).
- Shape equalities with variables (`numel [1, t * v] = numel [t, v]`): `show 1 * (t * v * 1) = t * (v * 1); ring`.
- Before Lee 2.47, one big `def` with a long chain of `let`s and nested `if`s could make `lee check` use gigabytes
  (lee-requests #5, fixed in 2.47): small helpers keep it fast on older Lee. `Array.replicate`/`Array.filterMap` do not exist (`Array.mkArray`, `filter` + `map`); there is no `HPow`.
- In a multi-line structure literal or `{ s with … }`, each field line needs a trailing comma. A multi-line `#eval let …`
  does not parse: use a `def`.
- `←` needs parentheses after `if` (`if (← e) then`) and cannot open a `match` inside a `let … :=` or a structure field
  (bind it with `let x ← e` first); `let x ← if c then do …` does not parse: move the branch into a helper. In an
  equation-style `def` (`| 0 => …`), write `pure …`, not `return …`, as an arm's whole body. Use recursion with fuel
  instead of `while` in pure-style code; `partial def` needs `Inhabited` of the result. Matmul-heavy code: the
  interpreter does ~40 MFLOP/s natively (`Tensor.matmul` is a recursive dot product, bit-identical to `Cpu`).
- A function used in `decide` (e.g. `Shape.numel` in a `reshape` proof) must be `@[reducible]`.
