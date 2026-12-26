# leeai

[繁體中文](README.tw.md)

AI written in [Lee](https://github.com/ccc-lee/lee): float tensors whose shapes are in their types, a tensor op
IR with automatic differentiation, an MLIR backend that compiles whole training runs (CPU, f32, and the Apple GPU
through Metal Performance Shaders), and packages in the spirit of PyTorch, NumPy, R, scikit-learn, gym, scipy, networkx and sympy.

- Version 1.0: every roadmap item through v0.33 is done; works with Lee 1.4.16, 2.0 and 2.1.
- Roadmap (Chinese): [doc/roadmap.md](doc/roadmap.md)
- What leeai needs from Lee: [doc/lee-requests.md](doc/lee-requests.md)
- Tests: `./test.sh` (set `LEE` to the lee executable; Lee 1.4.4 or newer; tested with 1.4.14). Every step runs under a memory cap
  (`LEEAI_MEM_MB`, default 3000).

```lean
import Leeai
open Leeai

def a : Tensor [2, 3] := Tensor.ofList [2, 3] [1, 2, 3, 4, 5, 6]
def b : Tensor [3, 2] := a.transpose
#eval IO.println ((a.matmul b).pretty 1)   -- [[14.0, 32.0], [32.0, 77.0]]
```

## What is inside

| Part | Modules | Contents |
|---|---|---|
| core | `Tensor`, `NdArray`, `Linalg`, `Numerics`, `Rand` | shape-typed tensors; NumPy-style extras; `det`, `solve`, `inv`, LU, Cholesky, QR, `eigh`, SVD, `lstsq`, `pinv`; FFT, convolution, integration, `polyfit`, `interp`, CSR sparse matrices; a reproducible PRNG |
| autodiff | `Ir`, `Autograd`, `Ops`, `Proofs` | op IR with reference semantics, reverse mode by tracing, forward mode, the backward pass as IR; proofs that the reverse rules equal the symbolic derivative |
| backend | `Mlir`, `Metal`, `Cpu` | tapes lowered to linalg/tensor/arith/math, run with `mlir-runner`; targets `cpu` (f64), `f32`, `mps`; a whole tape as generated Metal kernels on the Apple GPU, or as one generated C program (bit-identical to the interpreter) |
| nn | `Nn/` | parameters, `Linear`, `Conv2d`, LeNet, LayerNorm, BatchNorm, GroupNorm, ResNet, embeddings, multi-head attention, Transformer, SGD/Adam/AdamW and schedules, training compiled to MLIR, safetensors and PyTorch `.pt`, Llama inference (SmolLM2) with a BPE tokenizer, DDPM |
| rstat | `RStat/` | R's API: descriptive statistics, `summary`, 17 distributions (d/p/q/r), `t.test` and other tests printed like R, `aov`, `p.adjust`, `lm`, `prcomp` |
| world | `World/` | gym-like environments (CartPole-v1, FrozenLake-v1), `make` with render modes (ansi, human: a browser animation over WebSocket, none), Q-learning, REINFORCE, PPO for discrete and continuous actions with checkpoints, any Gymnasium environment through a closed-loop TCP bridge |
| plot | `Plot/` | R's base graphics (`plot`, `hist`, `barplot`, `boxplot`, `lines`, `abline`, `legend`, …) to SVG with R's `pretty` ticks, multi-panel pages, an offline interactive HTML page, a local viewer |
| ml | `Ml/` | scikit-learn's API: metrics, scalers, datasets, linear/ridge/lasso/logistic regression, kNN, naive Bayes, decision trees, random forests, LinearSVC, k-means, PCA, cross-validation, grid search |
| opt | `Opt/` | gradient descent and Adam with autograd gradients, hill climbing, simulated annealing, a genetic algorithm, simplex LP, branch-and-bound MILP (as scipy) |
| graph | `Graph/` | networkx-style graphs: traversals, Dijkstra, Bellman-Ford, Floyd–Warshall, A*, MST, components, max flow, PageRank, centralities; a proof that certified BFS paths are shortest |
| anim | `Anim/` | manim-style animations: objects, a clip timeline, frame SVGs and one animated (SMIL) SVG |
| sym | `Sym/` | sympy-style symbolic expressions: canonical form, `expand`, `diff`, `integrate`, `solve`, `linsolve`, `series`, `limit`, LaTeX |
| exact | `Exact/` | Lee's former `Std.Tensor`/`TensorAD`/`Nn`: tensors over any scalar, integer AD, fixed-point layers |

## Examples

Build one with `lee build -o build/x examples/x.lee` and run it from the repository root (`./test.sh` builds
and checks them all). MNIST needs `scripts/get-mnist.sh`, CIFAR-10 `scripts/get-cifar10.sh`, SmolLM2
`scripts/get-smollm2.sh`.

| Example | Contents | Result |
|---|---|---|
| `demo.lee` | linear regression, XOR, a gradient by hand, mini-batches, StepLR, weight decay, dropout | every value as expected, 1 s |
| `xor.lee`, `spiral.lee` | small MLPs with Adam/AdamW, warmup-cosine schedule, gradient clipping | converge |
| `mnist_mlir.lee` | MNIST MLP 784-64-10, the whole training compiled to MLIR | 85.3 % on 1000 test images, 7 s |
| `mnist_mps.lee` | the same MLP and LeNet on cpu, f32 and the Apple GPU (MPS) | same losses on all three; LeNet 91.0 % |
| `lenet.lee` | LeNet-5 on MNIST through MLIR | 90.6 %, 18 s |
| `resnet.lee` | ResNet-8 with BatchNorm on 500 CIFAR-10 images through MLIR | loss 2.25 → 1.75, 31 % test accuracy, 73 s |
| `gpt.lee` | character-level GPT (one head) on a Chinese corpus; saved as `.pt` and reloaded bit for bit | loss 3.6 → 0.87, 3 s |
| `chargpt.lee` | the library's Transformer (2 layers, 2 heads) with temperature and top-k sampling | loss 3.81 → 0.77, 13 s |
| `smollm2.lee` | SmolLM2-135M from its Hugging Face files (BF16 safetensors, `tokenizer.json`) | same prompt tokens and greedy tokens as transformers; 11 min (`--all`) |
| `ddpm.lee` | denoising diffusion on 14×14 MNIST, trained through MLIR, ancestral sampling | samples in `build/ddpm.svg` |
| `rstat_demo.lee` | R-style statistics | output as R prints it |
| `plot_demo.lee` | six R-style plots on one page, SVG and interactive HTML | `build/plot_demo.svg`, `.html` |
| `anim_pythagoras.lee` | a 14-second Pythagorean theorem animation | `build/anim_pythagoras.svg` plays in a browser |
| `backends_train.lee` | an iris MLP trained 40 steps by the interpreter, the C backend and MLIR | C equal to the interpreter bit for bit, MLIR within 1e-9 |
| `cpu_bench.lee` | the same MLP step as one generated C program | equal to the interpreter bit for bit; 7.8 ms per step |
| `metal_bench.lee` | one MLP training step (forward + backward) on the GPU with generated Metal kernels, against MLIR cpu/mps | 0.91 s for compile + 20 steps vs 5–7 s through MLIR |
| `opt_demo.lee`, `graph_demo.lee`, `sym_demo.lee` | an LP, a knapsack, Rosenbrock with autograd; a road network, PageRank, max flow; calculus as sympy prints it | same as scipy, networkx, sympy |
| `ml_demo.lee` | iris: PCA, a regression line, k-means, kNN decision regions, drawn with plot | same numbers as scikit-learn |
| `frozenlake.lee` | Q-learning on the slippery FrozenLake | greedy success 0.736 (optimum ≈ 0.74) |
| `cartpole.lee` | REINFORCE and PPO on CartPole-v1 with nn networks | PPO solves it (greedy mean ≥ 475), 70 s |
| `gym_bridge.lee` | leeai's CartPole against gymnasium's through a subprocess | trajectories equal to 5e-8 |
| `world_demo.lee` | text traces of FrozenLake and CartPole, gym-style handles and render modes | as leanai's world demo |
| `world_random.lee` | random policies, one table row per episode (`--episodes`, `--seed`) | FrozenLake 1.3 % goals, CartPole 22 steps (3000 episodes) |
| `world_cartpole.lee`, `world_frozenlake.lee` | `--mode ansi` (terminal), `human` (browser at `http://127.0.0.1:8766/` / `8765`, buttons restart, pause, slow, fast), `none` | closed-form policies, no training: CartPole's balancing controller holds 500 steps, FrozenLake's optimal policy (value iteration) succeeds 74 % |
| `world_gymenv.lee` | a random policy on any Gymnasium environment (`--env Pong-v4`, `Walker2d-v5`, `Humanoid-v5`, `--opt key=value`) | Pong 2000 steps in 1.6 s |
| `world_ppo.lee` | PPO: `--mode train` (time budget, checkpoint, `--resume`), `eval`, `play`; `--selftest` gradient check | CartPole-v1 (`--hidden 32`): 500 steps after 1.2 min, 100/100 eval episodes at 500; FrozenLake 0.59 success after 12 min (optimum 0.74, from value iteration) |
| `exact_xor.lee` | XOR with the exact (integer) tensors | learns XOR |
| `mnist_mlp.lee` | the MNIST MLP in the interpreter (`--all`) | 85.3 %, 6 min |

## License

See [LICENSE](LICENSE).
