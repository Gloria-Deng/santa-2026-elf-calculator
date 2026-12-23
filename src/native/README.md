# 原生 C++20 / CUDA 盆地跳转引擎

`santa_basin_hopper` 从已有合法程序建立数值配方图，再把目标值换成另一种等价构造，最后重新排入 48 个寄存器。它只把整型候选搜索放到 GPU；程序排程和最终合法性检查仍由 C++ 完成。

## 数学构造

第一类候选搜索

```text
target = hub * q + residue
target = hub * q - residue
```

其中 `hub`、`q`、`residue` 已在当前配方图中存在，乘积和加减结果都受题目的 `value_limit` 约束。CUDA 内核并行枚举 `(target, hub, q)`，用排好序的余数表查找可行的 `residue`。

第二类候选使用目标之间的差或和：如果目标之间的差已经存在，或者已有图节点等于两个目标之和，就尝试用一条加法或减法重新生成另一个目标。相同的 `q=1` 关系也会从内部共享节点和已有余数中寻找。

第三类候选把精确乘除扩展到整个图，而不只比较目标对；已有内部乘积可以直接除以已有因子得到目标，已有因子和商也可以直接相乘。

第四类候选探索新的因式构造：

```text
target = (hub1 * q1) + (hub2 * q2)
target = (hub1 * q1) - (hub2 * q2)
target = hub * (q1 + q2)
target = hub * (q1 - q2)
target = (hub1 + hub2) * q
target = (hub1 - hub2) * q
```

两乘积和差、因式系数和因式底座都使用受限池，并在写入图前检查依赖环。宽目标行还会按较低上限枚举，避免单题占满整段远端时间；每个周期会按候选排序尝试少量高收益构造，并优先捆绑共享乘积的候选。窄目标行会按固定间隔尝试有限深度的私有子图重建。

第五类候选把目标之间的关系也作为可新建的桥：如果两个目标的差值尚未出现、但能由已有节点一步得到，就先共享这个差值，再用一次加减生成其中一个目标；如果目标之间的商能由已有节点一步得到，则先共享商，再用一次乘法或整除生成目标；如果两个目标之和本身是第三个目标，则直接用这两个目标生成第三个目标。这些关系不要求桥接值已经存在于原图中。

同一桥接池还会尝试隐式商的双线性形式 `T = q * m +/- r`：`m` 与 `r` 来自现有图，`q` 只需能由现有节点一步生成。每个目标只检查当前商附近的两个 `q`，并限制候选数量，避免宽题重新回到全量笛卡尔枚举。桥接池对加法和乘法利用交换性去重，但对减法和整除保留两个方向；否则 `x-y` 与 `x/y` 的新桥会被排序误删。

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

