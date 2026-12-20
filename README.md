# 圣诞精灵直线寄存器程序综合与 DAG 压缩（Santa 2026 Elf Calculator）

**Kaggle Santa 2026（圣诞精灵有限寄存器直线计算程序优化竞赛）** 的独立组合综合与编译器后端工程。任务要求在严格 **48 个正整数寄存器** 与单条指令四则运算约束（`+`, `-`, `*`, 整除 `/`）下，为 1,000 道高数值多目标算例生成总指令数最短的合法计算程序。

---

## 核心成绩与验证结果

- **2026-12-20 最新交件**：**124,168**（Kaggle ref `60157914`），由 19 道更短公开程序逐题合并得到。远端独立回放覆盖 `1,000 / 1,000` 题，非法题目为 0。
- **公开榜最优总指令步数（2026-12-09 刷新）**：**124,908**（提交编号 `59609186`，较前期 `127,306` 净压缩 **2,398 步**）。
- **48 寄存器资源可行性验证**：全 1,000 题通过超图 DAG 最小步长重构并严格排入 48 个正整数寄存器内零溢出。
- **100% 虚拟机逐指令确定性验证**：全量 `1,000 / 1,000` 题目通过严格虚拟机全量重放审计（含非负合法性、严格整除检查、值域上界检查及全部目标值驻留校验）。

---

## 原创后端编译与图融合管线

1. **多程序超图分解与集合覆盖融合（`src/dag_union.py`）**：
   - 解析多个候选直线程序中的每一个中间计算值节点，重构共同数值定义超有向无环图（Value-DAG）；
   - 通过贪心集合覆盖与局部节点替换压缩共享前置子树规模，极大促进多目标间的中间公共子表达式复用；
   - 设计基于活跃引用计数释放与 LRU 溢出重排的 **48 寄存器线性发射器**，消除人工指令冗余。
2. **跨指令窥孔重写与存活期感知重构（`src/peephole_rewrite.py`）**：
   - 分析已合法程序的等价代换模式，结合窥孔冗余消除进一步压榨寄存器生存压力。
3. **零依赖精确虚拟机重放审计与增量最优归并（`src/santa_io.py`、`src/incremental_merge.py`、`src/verify_merge.py`）**：
   - 严格还原官方四则指令语义（含 `a > b` 减法限制与整除断言），按严格步数更短短路条件毫秒级安全并入最优解集。目标值按“曾经产生过”判定，寄存器后续复用不会误判合法程序。

---

## 仓库结构

```text
santa-2026-elf-calculator/
├── src/
│   ├── santa_io.py           # 纯 Python puzlles 读取与严格 48 寄存器 VM 验证器
│   ├── dag_union.py          # 超图共同子表达式集合覆盖归并与 LRU 寄存器分配
│   ├── peephole_rewrite.py   # 等价数值图窥孔消元与指令重写器
│   ├── incremental_merge.py  # 步数严格改善快速短路递增融合器
│   ├── verify_merge.py       # 全量候选校验与最短合规合并脚本
│   └── score_submission.py   # 提交 CSV 总指令条数与单格字节限制核算工具
├── tests/
│   └── test_santa_vm.py      # 虚拟机语义与异常截断单元测试
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
# 1. 运行虚拟机语义单元测试
python -m unittest discover -s tests -p "test_*.py" -v

# 2. 对提交 CSV 统计总步数并核验最大单元格限制
python src/score_submission.py outputs/submission.csv

# 3. 执行多候选 DAG 融合优化与严格重放合入
SANTA_DIR=data/ python src/dag_union.py outputs/union.csv cand1.csv cand2.csv
SANTA_DIR=data/ python src/incremental_merge.py incumbent.csv outputs/union.csv outputs/merged.csv
```
