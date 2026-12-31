# leeai 路線圖

leeai 是用 Lee 寫的 AI 與科學計算套件：浮點張量、張量運算 IR、自動微分、MLIR 後端，以及建在上面的子套件——
神經網路（nn）、機器學習（ml，像 scikit-learn）、強化學習環境（world，像 gym）、統計（rstat，API 照 R）、繪圖（plot，
像 R 的基本繪圖），之後再加上 `leanai/sci` 的其他套件。
2026-12-25 從 Lee 拆出（Lee roadmap1.x 原 v1.10「MLIR 後端」、v1.11「神經網路套件」與 roadmap.md M13），
就像作業系統交給 leeos、硬體交給 leeda。Lee 需要改的地方（語言、編譯器、執行時期、效能）寫在
[lee-requests.md](lee-requests.md)，leeai 先以 workaround 處理。

機器限制：8 GB iMac、沒有 NVIDIA GPU。資料集、模型與平行工作都要小；資料集與權重可以直接下載到 `data/`
（使用者 2026-12-25 同意），安裝 MLIR／LLVM／GPU 工具鏈之前先問使用者。

狀態：✅ 完成　🔶 部分完成　⬜ 未開始　⏸ 暫停（等 Lee 或使用者）

## 設計

- **張量** `Tensor (s : Shape)`：形狀寫在型別裡（`Shape = List Nat`），資料是一個 row-major 的 `Array Float`
  （Lee 的 `Array` 在執行時期是連續的向量，唯一參照時就地更新）。形狀不合的運算是型別錯誤；需要算術關係的
  運算（`reshape` 要元素個數相同）以 `requires` 證明，字面形狀由 `decide` 自動證出。
- **張量 IR**：`Leeai.Ir` 的 `Op`（逐項、broadcast、matmul、reduce、reshape／transpose、conv、gather／scatter…）
  與節點陣列 `Graph`。IR 的直譯器就是 C／CPU 參考語意，之後的 MLIR 後端由 IR 產生 `linalg`／`tensor`／`arith`。
- **自動微分**：反向模式以追蹤（define-by-run）建出 IR 的 tape：使用者在 `G` monad 裡寫一般的 Lee 函數，
  `V s` 是 tape 上形狀為 `s` 的節點；`grad` 沿 tape 反向傳播。前向模式是對偶張量。兩者都可由同一個以型別類別
  抽象張量運算的 Lee 函數得到（運算子多載式的自動微分）。
- **證明**：Float 的運算在 Lee 裡是不透明的，所以數學性質證在一般的環（`Int`、`Rat`）或抽象的純量上：
  形狀由型別保證；微分規則（每個 `Op` 的 VJP）對應 `Std.AD`／`Std.TensorAD`；softmax／LayerNorm 的數值性質。

## 套件

一個 Lee 套件（`lee.toml`，`import Leeai` 匯入全部），裡面分成核心與子套件，每個子套件一個資料夾、一個總匯入模組，
可以單獨 `import`。參考來源是 `/Users/Shared/ccc/project/muse/lean/leanai` 的 Lean 版（`ai/irnn`、`ai/ml`、`ai/world`、
`sci/*`），API 照著改寫成 Lee，但資料一律用 leeai 的形狀型別張量。

| 子套件 | 模組 | 內容 | 參考（Lean 版） | 對照（Python） |
|---|---|---|---|---|
| 核心 | `Leeai.Shape`、`Tensor`、`Linalg`、`Rand`、`Ir`、`Autograd`、`Ops`、`Data`、`Mlir` | 形狀型別張量（像 NumPy）、線性代數、亂數、IR、自動微分、資料檔、MLIR 後端 | `sci/tensor` | numpy |
| nn | `Leeai.Nn`（`Nn/*`） | 參數、層、損失、最佳化器、編譯成 MLIR 的訓練、模型檔（safetensors、`.pt`） | `ai/irnn` | torch |
| rstat | `Leeai.RStat`（`RStat/*`） | API 照 R（照 `sci/rstat` 的風格：函數名與參數同 R，例如 `mean`、`sd`、`quantile`、`dnorm`／`pnorm`／`qnorm`／`rnorm`、`t.test` 寫成 `tTest` 並印出 R 的 htest 格式）：敘述統計、特殊函數、分布的 d／p／q／r、檢定（t、χ²…）、`lm`；資料是 `Array Float`（R 的數值向量），矩陣運算用核心的張量 | `sci/rstat` | R、scipy.stats |
| plot | `Leeai.Plot`（`Plot/*`） | SVG 繪圖：`plot`、`lines`、`points`、`abline`、`hist`、`barplot`、`boxplot`；互動 HTML；`showPlots` 用 `Std.Http` 在瀏覽器顯示 | `sci/rplot` | R base graphics、matplotlib |
| ml | `Leeai.Ml`（`Ml/*`） | 前處理、線性模型、kNN、樸素貝氏、決策樹、隨機森林、SVM、k-means、PCA、交叉驗證、指標、圖 | `ai/ml` | scikit-learn |
| world | `Leeai.World`（`World/*`） | 環境（CartPole、FrozenLake…）、像 `gym.make` 的介面、文字與瀏覽器動畫、強化學習 agent（Q-learning、REINFORCE／PPO） | `ai/world` | gymnasium |

相依關係：核心 ← nn、rstat；rstat ← plot；核心、rstat、plot ← ml；核心、nn、plot ← world。核心不依賴任何子套件。
nn 的程式維持在 `Leeai` 命名空間（既有程式不必改），其他子套件各用自己的命名空間（`Leeai.RStat`、`Leeai.Ml`…）。

另有 `Leeai.Exact`（`Exact/*`）：從 Lee 移交的 `Std.Tensor`（任意純量型別、形狀在型別裡的 `Vec`／`Matrix`／`Tensor`，
附已證明的定律）、`Std.TensorAD`（整數矩陣的反向自動微分）、`Std.Nn`（定點數的全連接層）。用於精確計算、教學與證明
（v0.6 把 IR 的 VJP 對應到它）；快的浮點張量是 `Leeai.Tensor`。不依賴其他 leeai 模組。

之後再加的 `sci` 套件（排在 v0.20 以後，順序可調）：`opt`（梯度法、爬山、模擬退火、基因演算法、LP、MILP）、
`graph`（圖與演算法，附證明）、`sym`（符號計算：化簡、微分、積分、解方程；DE、NM、QM 等應用）、`anim`（動畫場景）。
`ct`（計算理論）偏重定理證明，與 AI 關係較遠，先不排。

## 版本

| 版本 | 內容 | 狀態 |
|---|---|---|
| v0.1 | 專案骨架：路線圖、AGENTS.md、`test.sh`、lee-requests | ✅ |
| v0.2 | 浮點張量核心 `Leeai.Tensor`：建構、逐項、broadcast、matmul／bmm、reduce、reshape／transpose／permute、gather／scatter、conv2d、池化；可重現的亂數 `Leeai.Rand`（`tests/tensor.lee`、`conv.lee`、`rand.lee`） | ✅ |
| v0.3 | 張量 IR `Leeai.Ir` 與直譯器；反向模式自動微分 `Leeai.Autograd`（tape、`grad`）；以中央差分檢查每個運算的梯度（`tests/grad.lee`：35 個運算與一個共用節點的兩層網路） | ✅ |
| v0.4 | 前向模式（對偶張量）；以型別類別抽象張量運算，同一個 Lee 函數可求值、前向、反向微分；前向與反向結果相同（`Op.jvp`、`Leeai.Ops`、`tests/forward.lee`） | ✅ |
| v0.5 | 神經網路基礎 `Leeai.Nn`：Linear、激活（ReLU、GELU、SiLU、tanh、sigmoid）、損失（MSE、softmax cross-entropy）、最佳化器（SGD momentum、Adam／AdamW、學習率排程、梯度裁剪）；MLP 學會 XOR 與三類螺旋（`Leeai.Nn`、`Leeai.Optim`、`tests/optim.lee`、`examples/xor.lee`、`spiral.lee`）；GELU／SiLU 等激活在 v0.3 已是 IR 的逐項運算 | ✅ |
| v0.6 | 證明 I（`Leeai.Proofs`）：`Ir.Op.vjp` 的規則（add、mul、neg）改寫在 `Int` 上，以它們組成的反向傳播 `backIr` 證明等於 `Std.AD.deriv`（`backIr_spec`、`gradIr_spec`），因而等於 Lee 的 `AD.grad` 與前向模式（`gradIr_eq_grad`）；矩陣乘法的規則（`ā = c̄ bᵀ`、`b̄ = aᵀ c̄`）即 `Leeai.Exact.TensorAD.back`，其梯度在 `tests/exact_tensor_ad.lee` 與中央差分相同（矩陣版的定理未做） | ✅ |
| v0.7 | C／CPU 後端（不靠 Lee FFI，與 Metal 同架構）：`Cpu.lee` 把整張磁帶產生成一個 C 程式（每個節點一個函數，加總順序與直譯器相同，`-ffp-contract=off`；矩陣乘法用 4×8 暫存器區塊），以系統 clang `-O3 -march=native` 編譯，原始碼不變時重用執行檔，資料以二進位 f64 交換；支援全部 `Op`，`tests/cpu.lee` 與直譯器逐位元相同（誤差 0）；`examples/cpu_bench.lee`（784-128-10 MLP 的前向加反向）：直譯器 7.5 s、MLIR cpu 3.5 s、C 每次 7.8 ms（第一次編譯 0.6 s）、Metal 每次 1.35 ms | ✅ |
| v0.8 | 資料：IDX（MNIST）讀取、資料集與 batch、隨機打亂；safetensors 讀寫（F32／F64／F16／BF16，F32 就近捨入）；`scripts/get-mnist.sh`；`examples/mnist_mlp.lee`（784-64-10，2000 張訓練，測試準確率 85%） | ✅ |
| v0.9 | MLIR 後端 I（提前，使用者要求；本機已有 Homebrew LLVM 22 的 `mlir-opt`／`mlir-runner`）：IR 的前向圖降到 `linalg`／`tensor`／`arith`／`math`，經 LLVM 跑在 CPU；結果與 Lee 直譯器比對（`Leeai.Mlir`：所有 IR 運算，含 conv／pool（`linalg.conv_2d_nchw_fchw`、`pooling_nchw_*`）與 softmax；輸出以 `arith.bitcast` 印成 64 位元，`tests/mlir.lee` 誤差 < 1e-12） | ✅ |
| v0.10 | MLIR 後端 II：反向傳播也成為 IR（`gradNodes` 以既有運算加上 `…Back` 運算產生梯度節點，`tests/gradir.lee` 與 `backward` 完全相同，`tests/mlir.lee` 編譯後也相同）；整個訓練（取批次、前向、反向、SGD／Adam／AdamW 更新）編譯成一個帶 `scf.for` 的 MLIR 程式（`Leeai.Mlir.train`，`tests/mlirtrain.lee` 每步損失與最終參數與 Lee 迴圈相同）；`examples/mnist_mlir.lee`：與 `mnist_mlp.lee` 相同的每個 epoch 損失（1.393、0.519、0.363、0.288）與測試準確率 0.853，總時間 7 秒（直譯器原生 384 秒，約 55 倍；其中 mlir-runner `-O3` 約 1.2 秒） | ✅ |
| v0.11 | CNN：`Conv2d` 層（stride、padding、每通道偏差 `V.addChannel`）、MaxPool／AvgPool、`V.flattenBatch`；`LeNet`（ReLU、max pooling）；`tests/mlirtrain.lee` 的小 CNN 經 MLIR 訓練與 Lee 迴圈逐步相同；`examples/lenet.lee`：2000 張 MNIST、4 個 epoch，損失 1.861→0.249，測試準確率 0.906，總時間 18 秒（MLIR 訓練約 10 秒） | ✅ |
| v0.12 | 套件分層：核心與 `Nn/` 分開（`Nn.lee`→`Nn/Layers.lee`、`Optim`、`MlirTrain`→`Nn/Train`、`Safetensors`、`Pt` 移入 `Nn/`），建立 `RStat`、`Plot`、`Ml`、`World` 的骨架與總匯入模組；`tests/packages.lee` 檢查每個子套件都能匯入；AGENTS.md 的模組圖 | ✅ |
| v0.13 | nn 走 MPS（使用者要求，Apple M3、Metal 4）：`Mlir.Target`（`cpu` f64、`f32`、`mps`；`LEEAI_TARGET` 或 `runOn`／`trainOn`／`forwardOn` 指定）；f32 由 f64 程式逐行改寫（型別、超出 f32 範圍的常數、輸出前 `arith.extf`）；`mps` 再把每個 `linalg.matmul` 換成呼叫執行期函式庫 `runtime/mps/leeai_mps.m`（`MPSMatrixMultiplication`，系統 `/usr/bin/clang` 編譯到 `build/`，mlir-runner `-shared-libs` 載入，不必安裝工具鏈）；運算元複製進共用的 Metal buffer（依大小重複使用）；`tests/mps.lee` 前向、反向、卷積網路在 f32／mps 與直譯器差 < 1e-4；`examples/mnist_mps.lee`：MLP 三種目標的每個 epoch 損失相同（1.393、0.519、0.363、0.288），準確率 0.853；LeNet 經 MPS 準確率 0.910。時間（MLP，含產生與編譯）：cpu 7.6 秒、f32 11.1 秒、mps 11.8 秒；LeNet mps 23 秒（cpu 18 秒）——batch 50 的矩陣太小，GPU 啟動成本大於計算；卷積仍在 CPU（整張圖上 GPU 見 v0.29） | ✅ |
| v0.14 | 張量補齊 `Leeai.NdArray`（NumPy 對照，`sci/tensor` 的 Shape／UFunc）：`linspace`、`eye`、`diag`／`diagonal`／`trace`、`outer`、`concat`／`hconcat`、`slice`／`sliceCols`、`tile`、`flip`、`roll`、`pad2d`、`triu`／`tril`；比較成 0／1 遮罩（`gt`…`eq`）、`select`（`np.where`，`where` 是關鍵字）、`any`／`all`、`nonzero`、`clip`、`minimum`／`maximum`、`min`／`argmin`、`cumsum`、`argsort`／`sort`；`var`／`std`（ddof）、`norm`、`cov`、`corrcoef`；`tests/ndarray.lee` 與 numpy 2.5 的值相同（小數 4 位） | ✅ |
| v0.15 | 線性代數 `Leeai.Linalg`（`sci/tensor` 的 Matrix／Decomp，NumPy 的名稱）：`det`、`solve`、`inv`、`lu`（部分主元）、`cholesky`、`qr`（Householder，符號同 NumPy）、`eigh`（對稱，Jacobi）、`svd`（單邊 Jacobi）、`eigvals`（一般矩陣，位移 QR 迭代，複數對以 2×2 區塊讀出；只適合小矩陣）、`lstsq`、`pinv`、`matrixRank`；`tests/linalg.lee` 與 numpy／scipy 的值相同（小數 4 位） | ✅ |
| v0.16 | rstat（仿 R 的 API；R 的可選參數是最後一個選項結構，如 `pnorm 1.96 { lowerTail := false }`）：`Special`（gamma、beta、choose…）、`Format`（R 的 `format`、`format.pval`）、`Descriptive`（mean、var、sd、quantile type 7、fivenum、IQR、mad、cor、rank、table、scale、`summary` 印得和 R 一樣）、`Dist`（17 個分佈的 d/p/q/r，含 `lowerTail`、`logP`；`sample`、`setSeed`）、`Htest`／`Tests`（t.test、binom.test、prop.test、chisq.test、var.test、cor.test、ks.test、wilcox.test，印得像 R 的 `print.htest`；`aov`、`p.adjust`）、`Lm`（`lm`、`summary.lm`、`predict` 含區間）、`Multivar`（`prcomp`、`mahalanobis`）；`tests/rstat.lee`、`tests/rstat_tests.lee` 的數字與 scipy/numpy 相同到 6 位小數；`examples/rstat_demo.lee`。未移植：Kendall、fisher.test、shapiro.test、公式介面 | ✅ |
| v0.17 | plot（`sci/rplot`，照 R 的 base graphics）：`plot`／`plotIndex`／`curve`／`hist`／`barplot`／`boxplot`，加上 `lines`／`points`／`abline`／`text`／`segments`／`arrows`／`polygon`／`rect`／`title`／`legend`；R 的 `pretty` 刻度、`nclass.Sturges`、`hist(plot = FALSE)`、`boxplot.stats`（用 rstat 的 `fivenum`）；`renderSvg`、多圖 `figureSvg`（`mfrow`）、`saveSvg`；離線可用的互動 HTML（滑過看數值、滾輪或拖框縮放、平移、刻度重算）與 `showPlots`（`Std.Http` 伺服器）；`tests/plot.lee` 用 R 文件的例子與照 R 演算法手算的值，`examples/plot_demo.lee` 輸出 2×3 的頁面 | ✅ |
| v0.18 | ml I（`ai/ml`）：指標（accuracy、MSE、MAE、R²、混淆矩陣、precision／recall／F1 的 binary／micro／macro／weighted、classification report）、前處理（StandardScaler、MinMaxScaler、多項式特徵、`trainTestSplit`）、資料集（iris、`makeBlobs`／`makeMoons`／`makeRegression`／`makeClassification`）、LinearRegression（QR）、Ridge、Lasso（座標下降、對偶間隙停止）、LogisticRegression（多類 softmax、L2，牛頓法加線搜尋）、kNN 分類與迴歸、GaussianNB；模型的特徵數在型別裡；`tests/ml.lee` 在 iris 上與 scikit-learn 1.9.1 相同（係數、分數、報表到 4 位小數；邏輯迴歸機率到 3 位） | ✅ |
| v0.19 | ml II：決策樹（CART、Gini）、隨機森林（bootstrap、√d 個特徵）、LinearSVC（liblinear 的對偶座標下降，one-vs-rest）、k-means（k-means++、多次初始化取最小 inertia）、PCA（Linalg 的對稱特徵值，符號同 `svd_flip`）、`kFold`／`stratifiedKFold`（與 scikit-learn 相同的切法）、`crossValScore`、`gridSearch`；`tests/ml2.lee` 在 iris 上與 scikit-learn 相同（樹的深度與葉數、k-means inertia、PCA、交叉驗證分數、grid search；LinearSVC 收斂後係數到 4 位）；`examples/ml_demo.lee` 用 plot 畫 PCA 散佈、迴歸線、群集與 kNN 決策區域 | ✅ |
| v0.20 | world I：`World/CartPole.lee`（gymnasium 的物理與終止條件）、`World/FrozenLake.lee`（4×4、8×8，打滑時三個方向各 1/3）、`World/Env.lee`（`Env` 記錄、`make "CartPole-v1"` 等、`IO.Ref` 的有狀態 `Handle`（`reset`／`step` 回傳 obs、reward、terminated、truncated）、`rollout`、文字渲染、CartPole 的 HTML 動畫頁）、`World/Agents.lee`（表格 Q-learning，ε 線性遞減、平手隨機）；`tests/world.lee`：同樣 30 個動作下 CartPole 軌跡與 gymnasium 1.4 相同、FrozenLake 路徑相同、Q-learning 找到路；`examples/frozenlake.lee`：打滑的 FrozenLake 上貪婪策略成功率 0.736（最佳約 0.74，隨機 0.005） | ✅ |
| v0.21 | world II（`World/Pg.lee`，網路用 nn 的 `Linear`、Adam、磁帶上的梯度；`min`／`clip` 由 `abs`、`relu` 組成）：REINFORCE（正規化回報當基準線）與 PPO（價值網路預測回報/100、GAE、clip、打亂的小批次、觀測正規化、學習率線性衰減）；`examples/cartpole.lee`：REINFORCE 40 批從 33 步到 372 步（11 秒），PPO 第 15 批到 500 步上限，貪婪策略 5 局平均 ≥ 475（gym 的解決門檻；58 秒），輸出學習曲線 SVG 與動畫 HTML；`World/Gym.lee`：經 `IO.Process.output` 橋接 gymnasium，`examples/gym_bridge.lee` 200 個隨機動作下軌跡差 5e-8。閉迴路橋接需要可互動的子行程（lee-requests #13） | ✅ |
| v0.22 | 數值工具 `Leeai.Numerics`（`sci/tensor` 的 Numerics／Sparse，NumPy／SciPy 的名稱）：複數 `Cx`；`fft`／`ifft`（2 的冪用 radix-2，否則直接求和）、`rfftFreq`；`convolve`（full／same／valid）；`trapezoid`、`simpson`；`polyfit`（Vandermonde 加 `lstsq`）、`polyval`；`interp`；`cdist`；CSR 稀疏矩陣 `Csr m n`（`ofDense`、`toDense`、`mulVec`、`mulDense`、`transpose`）；`tests/numerics.lee` 與 numpy／scipy 相同。一般複數矩陣沒有做：複數特徵值由 `Linalg.eigvals` 給出 | ✅ |
| v0.23 | 正規化與殘差（`Nn/Norm.lee`，全部由既有的 IR 運算組成，所以自動有梯度與 MLIR）：`normRows`、`LayerNorm`、`BatchNorm2d`（訓練模式：用該批的統計量）、`GroupNorm`、`mulChannel`、殘差區塊 `ResBlock`、降採樣區塊 `DownBlock`（1×1 strided 捷徑）、`ResNet`（ResNet-8）；`Dataset.cifar10`、`scripts/get-cifar10.sh`；`tests/norm.lee`（梯度與中央差分相同，整個 ResNet 前向經 MLIR 與直譯器相同）；`examples/resnet.lee`：500 張 CIFAR-10、6 個 epoch，損失 2.248→1.745，測試準確率 0.314（機率 0.1），73 秒，峰值 1.5 GB。資料嵌在 MLIR 文字裡，2000 張會讓 Lee 執行期在釋放長串列時 stack 溢位（lee-requests #12；`Mlir.joinA` 已改成不建長串列） | ✅ |
| v0.24 | 注意力（`Nn/Attention.lee`）：`Embedding`、causal `MultiHeadAttention`（`h` 個寬 `k` 的頭，輸出投影按頭拆開）、pre-norm `TransformerBlock`（GELU 前饋）、decoder-only `Transformer`（token 與位置嵌入、`layers` 層、最後的 LayerNorm）、`Transformer.loss`（給 `Mlir.train` 的 token 模式）；`tests/attention.lee`：多頭注意力的梯度與中央差分相同、因果性（後面的 token 不影響前面的輸出）、Transformer 經 MLIR 與直譯器相同 | ✅ |
| v0.25 | 字元級 GPT：`sampleLogits`（temperature、top-k）、`Transformer.generate`；`examples/chargpt.lee`：2 層、2 頭的 Transformer 在中文語料上經 MLIR 訓練（15 個 epoch，損失 3.81→0.77，13 秒），取樣（T 0.8、top-5）與貪婪解碼都能續寫（例如「天上 → 天上有白雲」） | ✅ |
| v0.26 | DDPM（`Nn/Diffusion.lee`）：線性 β 排程、前向加噪、正弦時間嵌入、ε 預測器 `x_t + MLP(x_t, t)`（少了這條捷徑，大 t 時要學恆等映射，取樣會發散）、把加噪輸入、時間嵌入與目標噪聲打包成 `Mlir.train` 的整數列（損失裡用常數選擇矩陣切開）、Ho 等人的取樣（x̂₀ 裁到 [-1, 1]、後驗變異數 β̃）；`examples/ddpm.lee`：14×14 MNIST、2000 張 × 3 份、40 個 epoch 經 MLIR，損失 0.272 → 0.098，樣本離最近訓練數字 5.38（對照：同均值與標準差的高斯噪聲 6.89、保留的真實數字 3.83），存成 `build/ddpm.svg`；5 分鐘（`--all`）。小 U-Net 改用 MLP：卷積 U-Net 需要上採樣運算，留待之後 | ✅ |
| v0.27 | 小型 LLM 推論：SmolLM2-135M（使用者要求，取代 GPT-2）。`Nn/Llama.lee`（RMSNorm、RoPE、GQA 加 KV cache、SwiGLU、共用輸出嵌入，以 `Array Float` 逐 token 計算）、`Nn/Tokenizer.lee`（`tokenizer.json` 的位元組層級 BPE：GPT-2 的預切分、數字逐一、依排名合併、UTF-8 解碼）、`Safetensors.index`／`readEntry`（只讀需要的位元組範圍）；`scripts/get-smollm2.sh`；`examples/smollm2.lee`：兩個 prompt 的 token 與貪婪解碼的 8 個 token 都與 transformers 4.57（float32）相同（「Gravity is the force that → holds the Earth and the Moon together.」）。很慢：載入加生成 11 分鐘（每個 token 約 16 秒）、峰值 2.5 GB，所以標成 slow（`./test.sh --all`） | ✅ |
| v0.28 | 證明 II（`Proofs2.lee`，在 `Rat` 上，`lee report`：沒有公理）：減去平均後總和為 0，再乘上任何比例仍然平均為 0（LayerNorm 去掉仿射部分、rstat 的 `scale`、ml 的 `StandardScaler`）；對任何恆正且 `E (a + b) = E a * E b` 的函數（像 `exp`），softmax 的機率和為 1、所有 logit 加同一個常數不改變結果（實作減去最大值的理由）；`tests/proofs2.lee` 把定理套用到具體向量。只用 Lee 1.4.4 的戰術（`ring`、`linarith`；`field_simp` 要 1.5） | ✅ |
| v0.29 | 整張圖在 GPU 上（不安裝任何工具）：`Metal.lee` 自己產生 MSL，每個節點一個 kernel、每個輸出元素一個執行緒（反向的 `…Back` 運算也寫成 gather，不用 atomic），`runtime/metal/leeai_metal.m` 用系統 clang 建成小程式，執行時以 `newLibraryWithSource` 編譯，所有 kernel 放進一個 command buffer；支援全部 `Op`，f32；`tests/metal.lee` 與直譯器的相對誤差都在 3.4e-6 以內；`examples/metal_bench.lee`（784-128-10 MLP、batch 256 的前向加反向）：直譯器 13.2 s、MLIR cpu 5.0 s、MLIR mps 7.2 s（含編譯）、Metal 0.91 s（含編譯與 20 次執行，每次 GPU 1.6–2.4 ms）。IREE 路線不需要了；Metal 還沒有像 `Mlir.train` 那樣的整段訓練迴圈 | ✅ |
| v0.30 | opt（`sci/opt`，`Opt/`）：梯度下降（含動量）、Adam、中央差分梯度與 leeai 自動微分的梯度（`gradAD`）、離散與連續爬山法（隨機重啟）、模擬退火、實數編碼基因演算法、LP（兩階段單形法、Bland 規則：最優／不可行／無界）、MILP（LP 鬆弛上的分支定界）；`tests/opt.lee`：LP 與 MILP 的解與 scipy 1.18 的 `linprog`／`milp` 相同，Rosenbrock 用自動微分梯度加 Adam 收斂到 (1, 1)，Rastrigin 上退火與基因演算法接近 0 | ✅ |
| v0.31 | graph（使用者要求，像 networkx；`Graph/`）：`Graph`（有向／無向、加權、鄰接依插入順序）、產生器（complete、path、cycle、star、grid、G(n, p)）、BFS、DFS 前序、Dijkstra、Bellman-Ford（負環）、Floyd–Warshall、A*、Kruskal 最小生成樹、Kahn 拓撲排序、連通與強連通（Kosaraju）分量、Edmonds–Karp 最大流、PageRank、度數／接近／介數（Brandes）中心性、聚集係數；`tests/graph.lee` 的 18 項結果都與 networkx 3.7 相同；證明（`Graph/Proofs.lee`，沒有公理）：每條邊滿足 `d v ≤ d u + 1` 的距離證書使任何路徑長度不小於 `d`，`checkShortest` 把 BFS 的輸出變成經過檢查的證書，所以傳回的路徑是最短的 | ✅ |
| v0.32 | sym（使用者要求，像 sympy；`Sym/`）：有理數 `Q`、運算式 `Expr`（和、積、有理次方、sin／cos／tan／exp／log）、自動化簡成標準形（合併同類項與同底數、特殊值、平方根提出平方因數），sympy 的 `str` 與 `latex` 輸出；`expand`、`diff`、`integrate`（多項式、有理次方、一次式的 1/x、exp、sin、cos、log，依線性拆開）、`subs`、`evalf`、`solve`（一次、二次，帶根號）、`linsolve`（有理係數線性方程組）、`series`（泰勒展開）、`limit`（代入與 l'Hôpital）；`tests/sym.lee` 的 27 項結果都經 sympy 1.14 解析並驗證相等 | ✅ |
| v0.33 | anim（`sci/anim`，像 manim；`Anim/`）：場景由物件（文字、線段、箭頭、圓、矩形、多邊形、折線、點、函數圖形、座標軸）與時間軸組成，動畫有 fadeIn／fadeOut／create／write／shift／moveTo／scaleTo／rotateBy／indicate／transformTo（弧長重取樣的點集變形），可同時播放，有緩動函數；`sample` 取任一時刻的狀態，`renderFrameSvg` 輸出靜態幀，`renderSvg` 輸出單檔 SMIL 動畫 SVG，`writeFrames` 逐幀輸出（可交給 ffmpeg）；`tests/anim.lee` 移植原本的全部檢查，`examples/anim_pythagoras.lee` 是 14 秒的畢氏定理動畫 | ✅ |
| v1.0 | 確定：v0.1–v0.33 全部完成；整體驗收都達成（LeNet、ResNet、Transformer、字元級 GPT、DDPM 收斂；SmolLM2-135M 與 transformers 輸出相同 token；`examples/backends_train.lee` 同一個 MLP 在直譯器、C 後端（逐位元相同）與 MLIR（1e-9）上訓練出相同結果；rstat、ml、world、opt、graph、sym 與 R／scikit-learn／gymnasium／scipy／networkx／sympy 相同；每個子套件都有測試與範例，opt、graph、sym 補上 `opt_demo`、`graph_demo`、`sym_demo`）；`lee.toml` 版本 1.0.0；以 Lee 1.4.16 跑完整測試，整個函式庫（含 `Cpu`、`Metal`）也通過 Lee 2.0.0 的 `lee check`，證明不必改（2.0 的 `rw` 改變沒有影響） | ✅ |
| v1.1 | world 範例補齊（使用者要求「leanai 的 ai/world 範例 leeai 也都要有」）：`world_demo`（文字軌跡）、`world_random`（隨機策略表格）、`world_cartpole`／`world_frozenlake`（`--mode ansi\|human\|none`；human 是 `Std.WebSocket` 的瀏覽器動畫，按鈕 restart／pause／slow／fast，每個連線各自的環境；預設策略是封閉解：CartPole 平衡控制器、FrozenLake 價值迭代的最佳策略，成功率 0.74）、`world_gymenv`（任何 Gymnasium 環境：Lee 2.9 仍沒有子行程管線，改由 `scripts/gym_bridge.py` 在背景監聽 TCP，Lee 以 `Std.Net` 閉迴路驅動；Pong-v4、Walker2d-v5、Humanoid-v5 可用）、`world_ppo`（離散與連續動作、GAE、裁切比例、觀測與回報正規化、時間預算、每分鐘存檔與 `--resume`、eval／play、`--selftest` 梯度檢查相對誤差 3e-10；CartPole 1.2 分鐘達 500 步、評估 100/100；FrozenLake 12 分鐘 0.59）；新模組 `World/{WebAnim,Cli,Ppo}.lee`，`Env` 加 render 模式；`Tensor.matmul` 改成遞迴內積，快 2 倍且逐位元相同；`test.sh` 加 `-- args:` 與 `-- leeai: expect-subset`；`tests/world2.lee` | ✅ |
| v1.2 | 要求 Lee ≥ 2.52（使用者：「不用要求向上相容」）：`World.Gym` 的橋接改用 `IO.Process.spawn`（`python3 -u scripts/gym_bridge.py`，stdin/stdout 一行一個 JSON；不再有 TCP、埠號檔、背景 shell）；`matmul`、`conv2d`、`conv2dGradInput`、`conv2dGradWeight`、`maxPool2dGrad` 的內迴圈改用 `FloatArray`（逐位元相同；64³ matmul 1.85 → 1.42 ms，conv 前向加兩個梯度約快 2.8 倍）；`test.sh` 檢查 Lee 版本；lee-requests #1、#2、#5、#13 的替代做法移除 | ✅ |

**驗收**（整體）：LeNet、小 ResNet、小 Transformer、字元級 GPT、DDPM 都能訓練並收斂；SmolLM2-135M 推論與
參考實作輸出相同的 token；同一個 MLP 在 C 後端與 MLIR 後端上訓練出相同的結果（誤差內）；rstat、ml、world 的結果
與 R／scipy、scikit-learn、gymnasium 在同樣的輸入下相同（浮點誤差內）；每個子套件有測試與範例。

## 決策紀錄

| 日期 | 決定 |
|---|---|
| 2026-12-31 | 不再相容舊版 Lee（使用者：「不用要求向上相容，沒關係。我們這個專案只有我們在用」）：要求 Lee ≥ 2.52，採用 `FloatArray` 與 `IO.Process.spawn`，移除為舊版保留的替代做法 |
| 2026-12-26 | v1.0 確定（目標「一版接一版直到 v0.x 全部完成，然後進 v1.0」）：v0.7 C 後端與 v0.29 GPU 不再等 Lee 的 FFI 或安裝 IREE，改為產生 C／MSL 原始碼、以系統 clang 與 Metal 編譯、經檔案交換資料；同時支援 Lee 1.4.x 與 2.0 |
| 2026-12-25 | leeai 成立，接手 Lee roadmap1.x 原 v1.10、v1.11 與 M13 的 AI 工作；Lee 的 `Std.Tensor`、`Std.TensorAD`、`Std.AD`、`Std.Nn` 留在 Lee 當範例 |
| 2026-12-25 | 張量用 `Array Float` 連續儲存、形狀只在型別（不在執行時期另存）；元素個數的不變量由建構函數維持（`Tensor.mk` 只在本模組使用） |
| 2026-12-25 | MLIR 後端提前到 v0.9–v0.10（使用者要求「記得要支援 MLIR」）：本機已有 MLIR，不必安裝；它同時解決純 Lee 計算太慢的問題，C 核心（v0.7）改為等 Lee 的 FFI 需求 |
| 2026-12-25 | v0.10：資料以整數 `dense` 常數嵌入 MLIR 程式、每步的批次順序與學習率也是常數，訓練迴圈整個在 MLIR 裡跑，Lee 只負責產生程式與讀回結果；追蹤改用只記錄節點的 tape（`Tape.recordOnly`），不在直譯器裡計算 |
| 2026-12-25 | 模型存檔加上 PyTorch `.pt` 格式（使用者要求）：zip 用 Lee 的 `Std.Zip`（使用者要求 zip 由 Lee 做，不在 leeai 實作；對齊需求為 lee-requests #10），pickle 在 `Leeai.Pt` 讀寫；與 torch 2.12.1 互相讀寫驗證；範例 `demo.lee`、`gpt.lee` 參考 irnn 的範例 |
| 2026-12-25 | 擴大範圍（使用者要求）：除了 nn，加上 ml（像 scikit-learn）、world（像 gym）、rstat（`sci/rstat`，使用者要求名稱用 rstat、API 照 R）、plot（`sci/rplot`），之後再加 `sci` 的其他套件；張量部分由核心擴充（`sci/tensor` 的功能補進 `Leeai.Tensor`／`Linalg`），不另立套件；原 v0.12–v0.18 順延為 v0.22–v0.28。本機的 numpy、scipy、scikit-learn、gymnasium 當參考答案 |
| 2026-12-25 | 接手 Lee 的 `Std.Tensor`、`Std.TensorAD`、`Std.Nn`（使用者決定；Lee 凍結自己的副本、2.0 移除）：放在 `Leeai.Exact`，與浮點的 `Leeai.Tensor` 分開（用途不同：精確計算與證明），換命名空間避免與 Lee 凍結的頂層 `Vec`／`Matrix`／`Tensor` 衝突；測試 `tests/exact_*.lee`、`tests/reject/exact_shape.lee`（`lee test` 會檢查 `-- error:` 檔案確實編譯失敗）、範例 `examples/exact_xor.lee` |
| 2026-12-25 | v0.27 的 LLM 測試改用 SmolLM2-135M（使用者要求「GPT-2 不要，改成用 smollm2:135m」） |
| 2026-12-25 | nn 要經 MLIR 支援 iMac 的 MPS（使用者要求）：先走「MLIR 在 CPU 上跑、重的運算呼叫 MPS」的路線（v0.13），因為 MPS 只要系統內建的框架與 clang（已驗證：`MPSMatrixMultiplication` 在 M3 上可用），不必安裝；整張圖在 GPU 上的路線（IREE Metal、SPIR-V→MSL）排在 v0.29 |
| 2026-12-25 | 改用發佈版 lee 1.3.0（PATH 上）測試；它沒有二進位檔 I/O，以 `xxd` 繞過 |
| 2026-12-25 | 自動微分先用追蹤式 tape（`G` monad）而不是編譯器轉換：不必改 Lee，tape 本身就是後端要編譯的 IR |
