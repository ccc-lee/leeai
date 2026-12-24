# leeai 路線圖

leeai 是用 Lee 寫的 AI 套件：浮點張量、張量運算 IR、自動微分、後端（C／CPU，之後 MLIR）與神經網路套件。
2026-12-25 從 Lee 拆出（Lee roadmap1.x 原 v1.10「MLIR 後端」、v1.11「神經網路套件」與 roadmap.md M13），
就像作業系統交給 leeos、硬體交給 leeda。Lee 需要改的地方（語言、編譯器、執行時期、效能）寫在
[lee-requests.md](lee-requests.md)，leeai 先以 workaround 處理。

機器限制：8 GB iMac、沒有 NVIDIA GPU。資料集、模型與平行工作都要小；下載資料集或權重、安裝 MLIR／LLVM／GPU
工具鏈之前先問使用者。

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

## 版本

| 版本 | 內容 | 狀態 |
|---|---|---|
| v0.1 | 專案骨架：路線圖、AGENTS.md、`test.sh`、lee-requests | ✅ |
| v0.2 | 浮點張量核心 `Leeai.Tensor`：建構、逐項、broadcast、matmul／bmm、reduce、reshape／transpose／permute、gather／scatter、conv2d、池化；可重現的亂數 `Leeai.Rand`（`tests/tensor.lee`、`conv.lee`、`rand.lee`） | ✅ |
| v0.3 | 張量 IR `Leeai.Ir` 與直譯器；反向模式自動微分 `Leeai.Autograd`（tape、`grad`）；以中央差分檢查每個運算的梯度（`tests/grad.lee`：35 個運算與一個共用節點的兩層網路） | ✅ |
| v0.4 | 前向模式（對偶張量）；以型別類別抽象張量運算，同一個 Lee 函數可求值、前向、反向微分；前向與反向結果相同（`Op.jvp`、`Leeai.Ops`、`tests/forward.lee`） | ✅ |
| v0.5 | 神經網路基礎 `Leeai.Nn`：Linear、激活（ReLU、GELU、SiLU、tanh、sigmoid）、損失（MSE、softmax cross-entropy）、最佳化器（SGD momentum、Adam／AdamW、學習率排程、梯度裁剪）；MLP 學會 XOR 與三類螺旋（`Leeai.Nn`、`Leeai.Optim`、`tests/optim.lee`、`examples/xor.lee`、`spiral.lee`）；GELU／SiLU 等激活在 v0.3 已是 IR 的逐項運算 | ✅ |
| v0.6 | 證明 I：IR 的 VJP 規則在 `Int` 上等於 `Std.AD.deriv`（`grad_spec` 的對應）；矩陣乘法的 VJP 對應 `Std.TensorAD.back` | ⬜ |
| v0.7 | C／CPU 後端：熱點（matmul、conv、逐項）改由 C 核心執行，結果與 Lee 直譯器相同（浮點容許誤差）；基準測試 | ⬜ |
| v0.8 | 資料：IDX（MNIST）讀取、資料集與 batch、隨機打亂；safetensors 讀寫 | ⬜ |
| v0.9 | CNN：Conv2d（stride、padding）、MaxPool／AvgPool、Flatten；LeNet 在 MNIST（小子集）上收斂 | ⬜ |
| v0.10 | 正規化與殘差：LayerNorm、BatchNorm、GroupNorm、Dropout、殘差區塊；小型 ResNet | ⬜ |
| v0.11 | 注意力：Embedding、multi-head attention（causal mask）、Transformer 區塊；序列到序列小任務 | ⬜ |
| v0.12 | 字元級 GPT：訓練與取樣（temperature、top-k） | ⬜ |
| v0.13 | DDPM：小 U-Net、noise schedule、在 MNIST 上取樣 | ⬜ |
| v0.14 | GPT-2 small 推論：載入 safetensors 權重，輸出與參考實作相同的 token（下載權重前先問） | ⬜ |
| v0.15 | 證明 II：softmax 的和為 1、平移不變；LayerNorm 輸出的平均為 0（在 `Rat` 或抽象的有序體上） | ⬜ |
| v0.16 | MLIR 後端：IR 降到 `linalg`／`tensor`／`arith`，經 LLVM 跑在 CPU；與 C 後端比對（安裝前先問） | ⬜ |
| v0.17 | GPU：`gpu` dialect（這台機器上是 Metal 或 Vulkan）；裝置記憶體與傳輸 | ⬜ |

**驗收**（整體）：LeNet、小 ResNet、小 Transformer、字元級 GPT、DDPM 都能訓練並收斂；GPT-2 small 推論與
參考實作輸出相同的 token；同一個 MLP 在 C 後端與 MLIR 後端上訓練出相同的結果（誤差內）。

## 決策紀錄

| 日期 | 決定 |
|---|---|
| 2026-12-25 | leeai 成立，接手 Lee roadmap1.x 原 v1.10、v1.11 與 M13 的 AI 工作；Lee 的 `Std.Tensor`、`Std.TensorAD`、`Std.AD`、`Std.Nn` 留在 Lee 當範例 |
| 2026-12-25 | 張量用 `Array Float` 連續儲存、形狀只在型別（不在執行時期另存）；元素個數的不變量由建構函數維持（`Tensor.mk` 只在本模組使用） |
| 2026-12-25 | 自動微分先用追蹤式 tape（`G` monad）而不是編譯器轉換：不必改 Lee，tape 本身就是後端要編譯的 IR |
