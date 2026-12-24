# leeai

AI written in [Lee](https://github.com/ccc2027/lee): float tensors whose shapes are in their types,
a tensor op IR, automatic differentiation, CPU (and later MLIR) backends, and a neural-network library.

- Roadmap (Chinese): [doc/roadmap.md](doc/roadmap.md)
- What leeai needs from Lee: [doc/lee-requests.md](doc/lee-requests.md)
- Tests: `./test.sh` (set `LEE` to the lee executable; Lee 1.2 or newer)

```lean
import Leeai
open Leeai

def a : Tensor [2, 3] := Tensor.ofList [2, 3] [1, 2, 3, 4, 5, 6]
def b : Tensor [3, 2] := a.transpose
#eval IO.println ((a.matmul b).pretty 1)   -- [[14.0, 32.0], [32.0, 77.0]]
```
