<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 圣诞精灵直线寄存器程序综合与 DAG 压缩（Santa 2026 Elf Calculator）

**Kaggle Santa 2026（圣诞精灵有限寄存器直线计算程序优化竞赛）** 的独立组合综合与编译器后端工程。任务要求在严格 **48 个正整数寄存器** 与单条指令四则运算约束（`+`, `-`, `*`, 整除 `/`）下，为 1,000 道高数值多目标算例生成总指令数最短的合法计算程序。

## 核心成绩与验证结果

- **最新交件（2026-12-23）**：**123,897 步**（Kaggle ref `60309874`，`COMPLETE`），全量 `1,000 / 1,000` 题在超算上独立回放通过（`missing=0, invalid=0`）。这次下降来自 12 月 22–23 日公开程序池的逐题合法择优合并。
- **48 寄存器可行性**：全部 1,000 题通过超图 DAG 重构并严格排入 48 个正整数寄存器内零溢出。
- **确定性虚拟机审计**：逐指令验证非负合法性、严格整除、值域上界及目标值历史驻留（目标值曾产生即可，不因后续寄存器复用误判）。

## 核心管线

1. **多程序超图分解与集合覆盖融合（`src/dag_union.py`）**：重构候选程序的共享数值定义 DAG，通过贪心集合覆盖与局部替换复用公共子表达式，并配合活跃引用计数与 LRU 溢出重排发射 48 寄存器线性程序。
2. **窥孔重写（`src/peephole_rewrite.py`）**：对合法程序执行等价代换与冗余消除，压缩寄存器生存压力。
3. **精确重放与增量归并（`src/santa_io.py`、`src/incremental_merge.py`、`src/verify_merge.py`）**：严格还原官方四则指令语义，按步数严格更短条件毫秒级安全并入最优解集。
4. **原生盆地跳转（`src/native/`）**：C++20 负责数值图改写、48 寄存器排程和合法性检查；CUDA 并行搜索 `hub * q ± residue` 数学构造，并支持无时间上限的长期搜索。

## 仓库结构

```text
santa-2026-elf-calculator/
├── src/
│   ├── santa_io.py           # 纯 Python 题面读取与严格 48 寄存器 VM 验证器
│   ├── dag_union.py          # 超图公共子表达式集合覆盖归并与 LRU 寄存器分配
│   ├── peephole_rewrite.py   # 等价数值图窥孔消元与指令重写器
│   ├── incremental_merge.py  # 步数严格改善快速短路递增融合器
│   ├── verify_merge.py       # 全量候选校验与最短合规合并脚本
│   ├── score_submission.py   # 提交 CSV 总指令条数与单格字节限制核算工具
│   └── native/               # C++20/CUDA 盆地跳转引擎与构造说明
├── tests/
│   └── test_santa_vm.py      # 虚拟机语义与寄存器复用单元测试
├── requirements.txt
└── LICENSE
```

## 快速开始

```bash
# 1. 运行虚拟机语义单元测试
python -m unittest discover -s tests -p "test_*.py" -v

# 2. 统计提交 CSV 总步数并核验单元格大小限制
python src/score_submission.py outputs/submission.csv

# 3. 执行多候选 DAG 融合与严格重放合入
SANTA_DIR=data/ python src/dag_union.py outputs/union.csv cand1.csv cand2.csv
SANTA_DIR=data/ python src/incremental_merge.py incumbent.csv outputs/union.csv outputs/merged.csv
```
