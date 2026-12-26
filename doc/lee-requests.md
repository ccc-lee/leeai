# 對 Lee 的需求

leeai 開發中遇到、需要 Lee（語言、編譯器、執行時期、標準函式庫、工具鏈）提供或修正的事項。leeai 不修改 Lee 的
repository，先以 workaround 處理，Lee 改好後再移除。

| # | 需求 | 目前的 workaround | 狀態 |
|---|---|---|---|
| 1 | 不裝箱的浮點陣列（例如 `FloatArray`：連續的 `double`，`get`/`set`/`size`/`push`，唯一參照時就地更新，可以把指標交給 `@[extern_c]` 的 C 函數）。`Array Float` 每個元素都是一個裝箱的值，矩陣乘法在原生程式上約 160 ns／乘加（C 約 1 ns），VM 上約 4 µs | 用 `Array Float`；熱點之後以 C 核心（v0.7）處理 | 待 Lee |
| 2 | `@[extern_c]` 能收發 `Array Float`（或 #1 的 `FloatArray`）與 `Array Nat`，讓 C 核心直接讀寫張量資料 | 尚無 | 待 Lee |
| 3 | `lee test` 與 `lee.toml` 能指定 `--ffi` 的 C 檔，讓用到 C 核心的測試照常由 `lee test` 執行 | `test.sh` 另外以 `lee run --ffi` 執行 | 已解決（Lee 1.4.14：`lee test --ffi LIB`，`lee.toml` 的 `[ffi]` 區段 `run`／`build`）；C 後端（v0.7）還等 #1、#2 |
| 4 | 安裝的 `lee`（PATH 上是 0.130.0，沒有 `lee self update`）落後於 Lee 1.2.0；需要發佈新版或讓舊版能更新 | 使用者以 `cargo install --git … --tag v1.3.0 lee` 裝了 1.3.0；`test.sh` 改用 PATH 上的 `lee` | 已解決（2026-12-25） |
| 5 | `lee check` 停不下來：`do` 區塊裡外層 `for` 有 `let mut`，內層 `for` 的 `if` 更新兩個 `let mut`，結果型別是 4 維的 `Tensor`（重現：`doc/repro/hang_pool_grad.lee`；較簡單的版本不會卡） | 內層迴圈改成 `List.foldl`（`Tensor.poolArgmax`） | 已知問題（Lee 1.4.12：elaborator 效能，內層 `if` 更新兩個 `let mut` 時每多一個 `let` 約慢 3.5 倍，重現檔在 lee 的 doc/repro/slow_do_lets.lee；這裡已拆成小函數避開） |
| 6 | 在 `def A.f` 裡呼叫另一個命名空間的同名函數 `B.f`（如 `Safetensors.parse` 裡的 `Json.parse`、`Store.load` 裡的 `Safetensors.load`）會解析成 `A.f` 自己，報成「遞迴」；`throw` 在 `Except` 的 `do` 裡推不出型別；`IO` 沒有 `throw`／`userError` | 改名（`Safetensors.decode`、`readFile`、`writeFile`）；寫成 `(Except.error … : Except String Unit)`；`die` 印訊息後 `IO.exit 1` | 部分解決（Lee 1.4.12：`do` 裡的 `throw` 敘述型別為 `Unit`，IO 用 `IO.throw (IO.userError msg)`；`B.f` 的名稱解析 Lee 重現不出來，再遇到時附最小程式） |
| 7 | 發佈版 1.3.0 沒有 `IO.FS.readBinFile`／`writeBinFile`（Lee 的 main 已有）；需要發佈含二進位檔 I/O 的版本，最好有不裝箱的 `ByteArray`（讀 500 MB 的 GPT-2 權重時，`Array UInt8` 每個位元組佔 8 bytes） | 不再需要：`readBytes`／`writeBytes` 用 `IO.FS.readBinFile`／`writeBinFile` | 已解決（Lee 1.4.0；2026-12-25 改用） |
| 8 | `s!` 插值：`{…}` 裡不能有字串字面值（`{f ["a"]}`）；某些插值之後 `\{` 報 unknown escape；`let f (x : T) : R := …` 區域函數不能寫 | 輔助定義、`{lb}`、`let f := fun (x : T) => …` | 已解決（Lee 1.4.12：`{…}` 裡可放字串字面值，`\{` 是字面大括號，可寫 `let f (x : T) : R := e`）；PATH 上仍是 1.4.4，升級後再改用 |
| 9 | 字串串接很慢（2026-12-25 再測：fold 累加器的 `acc ++ x` 已是線性，100 萬次 14 毫秒；`intercalate` 未再測）：`", ".intercalate` 串 150 萬個短字串要 372 秒（每次 `++` 都複製整個字串，成為平方時間）；`String.mk` 一個字元串列則是線性的。希望 `intercalate`／`String.join` 是線性時間，或有 `String` builder | `Leeai.Mlir.joinA` 先串字元串列再 `String.mk`（0.5 秒） | 已解決（Lee 1.4.12：`String.intercalate`/`join` 線性）；PATH 上仍是 1.4.4，升級後再改用 |
| 10 | `Std.Zip`：寫入不壓縮的項目時，可選擇讓每個檔案的資料對齊 64 位元組（像 `torch.save` 那樣用本地檔頭的 extra 欄位補齊），例如 `Zip.writeAligned 64 files`；`torch.load(mmap=True)` 需要對齊（一般的 `torch.load` 不需要） | 不再需要：`Pt.encode` 用 `Zip.writeAligned 64`（`torch.load(mmap=True)` 已驗證） | 已解決（Lee 1.4.3） |
| 11 | 讀檔案的一段位元組（例如 `IO.FS.readBinFileRange path off len`，或可 seek 的檔案 handle）。只要 47 MB 的 MNIST 訓練圖中前 2000 張時，`readBinFile` 會把整個檔案讀成裝箱的 `Array UInt8`（範例因此從 9.5 秒變 16.6 秒） | 不再需要：`readBytesAt` 用 `IO.FS.readBinFileRange` | 已解決（Lee 1.4.4） |
| 12 | 原生程式釋放很長的串列（例如 780 萬個字元的 `List Char`）時當掉：`EXC_BAD_ACCESS` 在 `lee_free_shell`，位址在 thread #2 的 stack 保護頁（遞迴釋放把 stack 用光；`ulimit -s` 無效）。希望釋放改成迴圈（或用顯式的工作堆疊） | `Mlir.joinA` 改用累加字串的 `++`（唯一參照時就地附加，線性），不建長串列 | Lee 重現不出來（`lee_free` 已是迭代的，推測是某個走訪串列的非尾遞迴函數；1.4.9 原生 780 萬字元的常見操作都正常）；再遇到時附確切程式、`lee build` 指令、版本與 lldb `bt 20` |
| 13 | 可互動的子行程：`IO.Process.spawn` 回傳可寫的 stdin 與可逐行讀的 stdout（像 Lean 的 `IO.Process.spawn` 加 `Child.stdin`/`stdout`），讓 Lee 程式能一步一步驅動 Python 的 gymnasium（閉迴路的代理人：每步送動作、讀觀測） | 閉迴路已能做（Lee 2.9 仍沒有）：`World.Gym.make` 在背景啟動 `scripts/gym_bridge.py`，它把連接埠寫進檔案、以 TCP 一行一個 JSON 服務，Lee 用 `Std.Net` 連線；仍希望有管線，就不必用連接埠檔與背景 shell | 有替代做法，仍待 Lee |
