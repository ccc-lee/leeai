# leeai

AI written in [Lee](https://github.com/ccc2027/lee): float tensors whose shapes are in their types,
a tensor op IR, automatic differentiation, an MLIR backend that compiles whole training runs, and a
neural-network library.

- Roadmap (Chinese): [doc/roadmap.md](doc/roadmap.md)
- What leeai needs from Lee: [doc/lee-requests.md](doc/lee-requests.md)
- Tests: `./test.sh` (set `LEE` to the lee executable; Lee 1.4.4 or newer)

```lean
import Leeai
open Leeai

def a : Tensor [2, 3] := Tensor.ofList [2, 3] [1, 2, 3, 4, 5, 6]
def b : Tensor [3, 2] := a.transpose
#eval IO.println ((a.matmul b).pretty 1)   -- [[14.0, 32.0], [32.0, 77.0]]
```

Models save and load as PyTorch `.pt` state dicts (`Store.savePt`, `Store.loadPt`; `torch.load` reads them)
and as safetensors.

## Examples

Build one with `lee build -o build/x examples/x.lee` and run it from the repository root
(`./test.sh` builds and checks them all; MNIST needs `scripts/get-mnist.sh`).

| Example | Contents | Result |
|---|---|---|
| `demo.lee` | linear regression, XOR, a gradient by hand, mini-batches, StepLR and weight decay, dropout | every value as expected, 1 s |
| `xor.lee`, `spiral.lee` | small MLPs with Adam/AdamW, warmup-cosine schedule, gradient clipping | converge |
| `mnist_mlir.lee` | MNIST MLP 784-64-10, the whole training compiled to MLIR | 85.3 % on 1000 test images, 7 s |
| `lenet.lee` | LeNet-5 on MNIST through MLIR | 90.6 %, 18 s |
| `gpt.lee` | character-level GPT (one attention head) on a 147-line Chinese corpus through MLIR; saved as a PyTorch `.pt` state dict and reloaded bit for bit; generation | loss 3.6 → 0.87, 3 s |
| `mnist_mlp.lee` | the MLP in the interpreter (slow: `./test.sh --all`) | 85.3 %, 6 min |
