# 从对称扇区到推理折叠的数学审计

2026-12-16 · [quat-qft-sim 审计基线 1c777f7d30](https://github.com/makai891124-prog/quat-qft-sim/tree/1c777f7d309377102780efa5eab8c846abcab84d) · [复核程序](check.py) · [跨项目总报告](https://github.com/makai891124-prog/manhua-agi-roadmap-and-audits/blob/main/research/math-audit-2026-12-16/INDEX.md)

**最值得推进的方向**　把“编码可行、演化闭合、误差可控”分别给出证据。`exp_froberg.py` 的残差与失败对照适合作为统一测试框架。Phase VI 关于折叠的 Lean 命题比实际数值主张弱，建议优先收窄其说明。

## 评审对抗试验

`formal/QuatSO4v2Unconditional.lean:646–669` 中的任意维 Givens 等距定理要求整数 $c^2+s^2=1$，只有四种有序对。相邻的 `matchgate_inference_folding_exact` 对任意函数证明 $(\lambda z.W(Mz))(x)=W(Mx)$，可由 `rfl` 结束。它不能单独推出具体矩阵乘法的转置方向、缓存正确性、浮点误差或运行性能。后续 Cayley 恒等式展示了可推广的有理参数化，可加入显式分母和归一化等距定理。

**第二评审质询**　正交矩阵能否保证有限精度两种计算路径相等？使用列向量约定，取

$$M=\frac15\begin{pmatrix}3&-4\\4&3\end{pmatrix},\qquad W=(3,4),\quad x=(1,2^{27})^\mathsf T.$$

有理数运算得 $W(Mx)=(WM)x=5$。每项乘法及加法分别舍入至 binary32，`check.py` 得前者 0、后者 5。大分量掩盖了与小分量有关的贡献。这是对逐位相等保证的反例，未模拟特定 GPU 的融合乘加、输入分布或真实模型误差。

`gcp_train/modeling_quat_so4_v2.py:780–890` 使用行向量 $xM$，投影层为 $xW^\mathsf T$。因此输入权重可替换成 $WM^\mathsf T$，输出权重可替换成 $M^\mathsf TW$，代码方向与此相符，SwiGLU 保留在两次映射之间。前提是权重冻结，`forward` 也检查非训练模式。训练、载入新权重或更新旋转角后须使缓存失效。`gcp_train/eval_benchmarks_v6.py:183–219` 已按容差检验，建议补充 fp16、bf16、极端动态范围、前两名 logit 间隔和缓存刷新回归集。若逐 logit 误差至多 $\eta$ 且原间隔超过 $2\eta$，第一名必不改变。

## 重点推导　一步闭合怎样延伸到长时

设 $V$ 等距嵌入，$A$ 为全空间演化，$B$ 为约化演化，$E=AV-VB$。`exp_froberg.py:160–173` 的 `certify_step` 测量嵌入及交织残差。逐项相消得到

$$A^N V-VB^N=\sum_{j=0}^{N-1}A^{N-1-j}E B^j.$$

若 $A$ 酉且 $\|B\|_2\le1+\delta$，则误差上界为 $\|E\|_2\sum_{j<N}(1+\delta)^j$。当 $\delta=0$ 且要求最坏误差不超过 $10^{-3}$，$10^{12}$ 周期需要一步残差至多 $10^{-15}$ 才能**凭此界**保证目标。容差 $10^{-11}$ 不能给该保证。二进制幂减少矩阵乘法次数，不能消去相干相位偏差。乘法舍入还要单独计入。取 $A$ 为平面小角转动、$V=e_1,B=1$ 即得近线性增长的短时下界。分段变基时应以 $A_jV_j-V_{j+1}B_j$ 逐段计费。

## 各条线的价值与反证要求

| 证据位置 | 价值、边界与改进 |
|---|---|
| `exp_q1_dict.py`、`exp_q2_lgt.py`、`exp_q2_supplement.py` | 四元数编码与独立复矩阵对照有价值。SU(2) 的自然表示不能直接代替一般多体复结构。FHK 的 $N_\tau=3$ 补测值 0.56204(25) 与 0.56121 尚差 0.00083，若只用前者括号误差为 3.32 倍。还需合并参考误差、热化、自相关与体积极限，不能凭趋近趋势判定一致。 |
| `exp_q3_ising.py`、`exp_q4_fold.py`、`exp_q5_trunc.py` | 高斯、稳定子与置换对称性各自减少成本。取对称单激发态 $(|01\rangle+|10\rangle)/\sqrt2$，仅对首位施加 $e^{-i\theta Z}$，反对称泄漏概率恰为 $\sin^2\theta$。须同时检验初态、生成元、局部扰动和读出。 |
| `exp_q6_emerge.py` 至 `exp_q11_ablation_nc1.py`、`fast_tableau.py` | 有限时间经典近似、拓扑障碍、Pauli 截断和速度对照有不同误差来源。先固定可观测量误差再比较规模，分别报告长程与局域模型、纯 Clifford 与掺入非高斯门的性能。可与[2026 年掺杂 matchgate 电路的二阶设计研究](https://arxiv.org/abs/2606.23800)对照，把掺杂数和位置作为可控变量。 |
| `exp_froberg.py` 的 `macaulay_hilbert`、`quotient_controls` 与 `formal/Fold.lean` | 交换多项式的 Hilbert 函数能计数候选商空间，仍需验证演化保持关系理想。保留重复生成元、移动基和四次扰动作为负控。 |
| `exp_q12_evolution.py` 及后续语言模型、`formal/QuatSO4v2Unconditional.lean:734–823` | 正交增量仅保证指定特征子空间上的线性读出不变。应报告锚点矩阵有效秩、谱尾、特征本身的变化及新提示误差。有限锚点零违例不能推出所有任务零遗忘。 |

在本目录运行 `python check.py` 即可重现有理及逐步浮点对照、整数单位圆枚举和旋转误差界。未重新编译 Lean、重采样格点或训练大模型。数值基准引用仓库记录，仅对上述小例进行了独立运算。
