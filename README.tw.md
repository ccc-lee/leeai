# leeai

[English](README.md)

用 [Lee](https://github.com/ccc-lee/lee) 寫的 AI：形狀寫在型別裡的浮點張量、帶自動微分的張量運算 IR、能把整個訓練過程
編譯成一支程式的 MLIR 後端（CPU、f32，以及經 Metal Performance Shaders 用 Apple GPU），還有仿照 PyTorch、NumPy、R、
scikit-learn、gym、scipy、networkx 與 sympy 的套件。

- 版本 1.2：路線圖到 v0.33 全部完成；需要 Lee 2.52.0 以上（`cargo install lee`）。
- 路線圖：[doc/roadmap.md](doc/roadmap.md)
- leeai 需要 Lee 提供的功能：[doc/lee-requests.md](doc/lee-requests.md)
- 測試：`./test.sh`（用 `LEE` 指定 lee 執行檔；需要 Lee 2.52.0 以上）。每一步都有記憶體上限（`LEEAI_MEM_MB`，預設 3000）。

```lean
import Leeai
open Leeai

def a : Tensor [2, 3] := Tensor.ofList [2, 3] [1, 2, 3, 4, 5, 6]
def b : Tensor [3, 2] := a.transpose
#eval IO.println ((a.matmul b).pretty 1)   -- [[14.0, 32.0], [32.0, 77.0]]
```

## 內容

| 部分 | 模組 | 內容 |
|---|---|---|
| 核心 | `Tensor`、`NdArray`、`Linalg`、`Numerics`、`Rand` | 形狀在型別裡的張量；NumPy 風格的函數；`det`、`solve`、`inv`、LU、Cholesky、QR、`eigh`、SVD、`lstsq`、`pinv`；FFT、摺積、數值積分、`polyfit`、`interp`、CSR 稀疏矩陣；可重現的亂數 |
| 自動微分 | `Ir`、`Autograd`、`Ops`、`Proofs` | 有參考語意的運算 IR、追蹤式反向模式、前向模式、反向傳播本身也是 IR；證明反向規則等於符號微分 |
| 後端 | `Mlir`、`Metal`、`Cpu` | 磁帶降到 linalg／tensor／arith／math，用 `mlir-runner` 執行；目標 `cpu`（f64）、`f32`、`mps`；把整張磁帶變成自己產生的 Metal kernel 在 Apple GPU 上跑，或產生成一個 C 程式（與直譯器逐位元相同） |
| nn | `Nn/` | 參數、`Linear`、`Conv2d`、LeNet、LayerNorm、BatchNorm、GroupNorm、ResNet、嵌入、多頭注意力、Transformer、SGD／Adam／AdamW 與學習率排程、編譯成 MLIR 的訓練、safetensors 與 PyTorch `.pt`、Llama 推論（SmolLM2）與 BPE 分詞器、DDPM |
| rstat | `RStat/` | 照 R 的 API：敘述統計、`summary`、17 種分佈（d/p/q/r）、印得和 R 一樣的 `t.test` 等檢定、`aov`、`p.adjust`、`lm`、`prcomp` |
| world | `World/` | 像 gym 的環境（CartPole-v1、FrozenLake-v1）、有 render 模式的 `make`（ansi、human：經 WebSocket 的瀏覽器動畫、none）、Q-learning、REINFORCE、支援離散與連續動作並可存檔的 PPO、經 Python 子行程使用任何 Gymnasium 環境 |
| plot | `Plot/` | R 的 base graphics（`plot`、`hist`、`barplot`、`boxplot`、`lines`、`abline`、`legend` 等）輸出 SVG，用 R 的 `pretty` 刻度，可多圖一頁，可輸出離線互動 HTML，並有本機檢視器 |
| ml | `Ml/` | scikit-learn 的 API：指標、標準化、資料集、線性／ridge／lasso／邏輯迴歸、kNN、單純貝氏、決策樹、隨機森林、LinearSVC、k-means、PCA、交叉驗證、grid search |
| opt | `Opt/` | 用自動微分梯度的梯度下降與 Adam、爬山法、模擬退火、遺傳演算法、單形法線性規劃、分支定界整數規劃（對照 scipy） |
| graph | `Graph/` | 像 networkx 的圖：走訪、Dijkstra、Bellman-Ford、Floyd–Warshall、A*、最小生成樹、連通分量、最大流、PageRank、中心性；並證明帶證書的 BFS 路徑是最短路徑 |
| anim | `Anim/` | 像 manim 的動畫：物件、時間軸、靜態幀 SVG 與單檔 SMIL 動畫 SVG |
| sym | `Sym/` | 像 sympy 的符號運算：標準形、`expand`、`diff`、`integrate`、`solve`、`linsolve`、`series`、`limit`、LaTeX |
| exact | `Exact/` | 原本 Lee 的 `Std.Tensor`／`TensorAD`／`Nn`：任意純量的張量、整數自動微分、定點數網路層 |

## 範例

用 `lee build -o build/x examples/x.lee` 建置，在專案根目錄執行（`./test.sh` 會全部建置並檢查）。MNIST 需要
`scripts/get-mnist.sh`，CIFAR-10 需要 `scripts/get-cifar10.sh`，SmolLM2 需要 `scripts/get-smollm2.sh`。

| 範例 | 內容 | 結果 |
|---|---|---|
| `demo.lee` | 線性迴歸、XOR、手算梯度、小批次、StepLR、權重衰減、dropout | 數值都符合預期，1 秒 |
| `xor.lee`、`spiral.lee` | 小型 MLP，Adam／AdamW、warmup-cosine 排程、梯度裁剪 | 收斂 |
| `mnist_mlir.lee` | MNIST MLP 784-64-10，整個訓練編譯成 MLIR | 1000 張測試圖 85.3%，7 秒 |
| `mnist_mps.lee` | 同樣的 MLP 與 LeNet，在 cpu、f32 與 Apple GPU（MPS）上 | 三者損失相同；LeNet 91.0% |
| `lenet.lee` | LeNet-5 經 MLIR 訓練 MNIST | 90.6%，18 秒 |
| `resnet.lee` | 帶 BatchNorm 的 ResNet-8，500 張 CIFAR-10，經 MLIR | 損失 2.25 → 1.75，測試準確率 31%，73 秒 |
| `gpt.lee` | 字元級 GPT（單頭），中文語料；存成 `.pt` 再讀回，位元完全相同 | 損失 3.6 → 0.87，3 秒 |
| `chargpt.lee` | 函式庫的 Transformer（2 層、2 頭），temperature 與 top-k 取樣 | 損失 3.81 → 0.77，13 秒 |
| `smollm2.lee` | 從 Hugging Face 檔案（BF16 safetensors、`tokenizer.json`）載入 SmolLM2-135M | prompt 的 token 與貪婪解碼的 token 都和 transformers 相同；11 分鐘（`--all`） |
| `ddpm.lee` | 14×14 MNIST 上的擴散模型，經 MLIR 訓練，逐步取樣 | 樣本在 `build/ddpm.svg` |
| `rstat_demo.lee` | R 風格的統計 | 輸出和 R 印的一樣 |
| `plot_demo.lee` | 一頁六張 R 風格的圖，輸出 SVG 與互動 HTML | `build/plot_demo.svg`、`.html` |
| `anim_pythagoras.lee` | 14 秒的畢氏定理動畫 | `build/anim_pythagoras.svg` 可在瀏覽器播放 |
| `backends_train.lee` | 同一個 iris MLP 用直譯器、C 後端與 MLIR 各訓練 40 步 | C 與直譯器逐位元相同，MLIR 在 1e-9 內 |
| `cpu_bench.lee` | 同一步 MLP 產生成 C 程式執行 | 與直譯器逐位元相同；每步 7.8 ms |
| `metal_bench.lee` | 用自己產生的 Metal kernel 在 GPU 上跑一步 MLP 訓練（前向加反向），與 MLIR cpu／mps 比較 | 編譯加 20 步共 0.91 s，MLIR 要 5–7 s |
| `opt_demo.lee`、`graph_demo.lee`、`sym_demo.lee` | 線性規劃、背包問題、用自動微分的 Rosenbrock；道路網、PageRank、最大流；照 sympy 輸出的微積分 | 與 scipy、networkx、sympy 相同 |
| `ml_demo.lee` | iris：PCA、迴歸線、k-means、kNN 決策區域，用 plot 畫 | 數字與 scikit-learn 相同 |
| `frozenlake.lee` | 打滑 FrozenLake 上的 Q-learning | 貪婪策略成功率 0.736（最佳約 0.74） |
| `cartpole.lee` | CartPole-v1 上的 REINFORCE 與 PPO，網路用 nn | PPO 解決（貪婪平均 ≥ 475），70 秒 |
| `gym_bridge.lee` | 經子行程把 leeai 的 CartPole 與 gymnasium 比對 | 軌跡相差 5e-8 以內 |
| `world_demo.lee` | FrozenLake 與 CartPole 的文字軌跡、gym 風格的 handle 與 render 模式 | 與 leanai 的 world demo 相同 |
| `world_random.lee` | 隨機策略，每回合一列表格（`--episodes`、`--seed`） | FrozenLake 1.3 % 到達、CartPole 22 步（3000 回合） |
| `world_cartpole.lee`、`world_frozenlake.lee` | `--mode ansi`（終端機）、`human`（瀏覽器 `http://127.0.0.1:8766/`／`8765`，按鈕：重新開始、暫停、慢、快）、`none` | 封閉解策略，不需訓練：CartPole 平衡控制器撐滿 500 步，FrozenLake 最佳策略（價值迭代）成功率 74 % |
| `world_gymenv.lee` | 任何 Gymnasium 環境上的隨機策略（`--env Pong-v4`、`Walker2d-v5`、`Humanoid-v5`、`--opt key=value`） | Pong 2000 步 1.6 秒 |
| `world_ppo.lee` | PPO：`--mode train`（時間預算、存檔、`--resume`）、`eval`、`play`；`--selftest` 梯度檢查 | CartPole-v1（`--hidden 32`）：1.2 分鐘達 500 步，評估 100/100 回合 500 步；FrozenLake 訓練 12 分鐘成功率 0.59（最佳 0.74，由價值迭代算出） |
| `exact_xor.lee` | 用精確（整數）張量學 XOR | 學會 XOR |
| `mnist_mlp.lee` | 直譯器裡的 MNIST MLP（`--all`） | 85.3%，6 分鐘 |

## 授權

見 [LICENSE](LICENSE)。
