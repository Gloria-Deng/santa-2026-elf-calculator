# 原生 C++20 / CUDA 盆地跳转引擎

`santa_basin_hopper` 从已有合法程序建立数值配方图，再把目标值换成另一种等价构造，最后重新排入 48 个寄存器。它只把整型候选搜索放到 GPU；程序排程和最终合法性检查仍由 C++ 完成。

## 数学构造

第一类候选搜索

```text
target = hub * q + residue
target = hub * q - residue
```

其中 `hub`、`q`、`residue` 已在当前配方图中存在，乘积和加减结果都受题目的 `value_limit` 约束。CUDA 内核并行枚举 `(target, hub, q)`，用排好序的余数表查找可行的 `residue`。

第二类候选使用目标之间的差：如果 `abs(target_a - target_b)` 已存在，就尝试用一条加法或减法重新生成另一个目标。每次跳转可以同时改写最多三个目标，再由排程器比较新旧程序长度。

## 远端编译与运行

在有 CUDA 的机器上：

```bash
cmake -S src/native -B build -DSANTA_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
build/santa_basin_hopper \
  --puzzles puzzles.csv \
  --best best.csv \
  --out candidate.csv \
  --seconds 0 \
  --iterations 0
```

`--seconds 0` 和 `--iterations 0` 都表示不设上限。没有 CUDA 编译器时，CMake 会自动使用空实现，程序仍可在 CPU 上编译；全量搜索应放到 `D:\Desktop\超算` 对应的远端会话中。

常用调节项：

- `--proposals`：每次换盆尝试的候选数量。
- `--schedule-trials`：同一数值图的寄存器排法次数。
- `--candidate-cap`：GPU 返回的候选上限。
- `--no-cuda`：明确关闭 GPU 搜索，便于比较。

