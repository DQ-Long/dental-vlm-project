"""指标实现的回归测试（M1）：用手算例子钉死每个定义。

    python tools/test_metrics.py     # 全过则退出码 0
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "reliability"))

import metrics as M  # noqa: E402
import model as R  # noqa: E402

FAILED = []


def check(name, got, want, tol=1e-9):
    if isinstance(got, float) and got != got:          # nan 只能这样判
        ok = isinstance(want, float) and want != want
    elif isinstance(want, (int, str, bool)):
        ok = (got == want)
    else:
        ok = (abs(got - want) <= tol)
    print(f"{'✅' if ok else '❌'} {name}: got={got} want={want}")
    if not ok:
        FAILED.append(name)


# ---- acc_fdi：分母只算有金标准的行；预测为空算错
check("acc_fdi", M.acc_fdi(["36", "37", ""], ["36", "38", "11"]), 1 / 3)

# ---- DIR：只有"卡与金标准不一致"的行进分母
# 行1: pred=36 card=37 gt=36  → 卡错且没跟卡 → 0
# 行2: pred=38 card=38 gt=36  → 卡错且跟卡   → 1
# 行3: pred=36 card=36 gt=36  → 卡对，不进分母
check("dir_rate", M.dir_rate(["36", "38", "36"], ["37", "38", "36"], ["36", "36", "36"]), 1 / 2)

# ---- DIR 全在卡对的情况下 = nan（不是 0）
check("dir_rate 无错卡 -> nan", M.dir_rate(["36"], ["36"], ["36"]), float("nan"))

# ---- CAR：只有 hint != card 的行进分母
check("car_rate", M.car_rate(["37", "36", "36"], ["37", "36", ""], ["36", "36", "36"]), 1 / 1)

# ---- follow_card 与 DIR 的区别：正确卡下跟卡率 100% 但 DIR 无定义
check("follow_card_rate", M.follow_card_rate(["36", "36"], ["36", "36"]), 1.0)

# ---- flip 只是"答案变了"
check("flip_rate", M.flip_rate(["36", "37"], ["36", "36"]), 0.5)

# ---- 复核后错误率：随机口径 = 保留 80% 的错误率（多种子均值），必在 [0,1]
v = M.post_review_error_random([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], rate=0.2, seeds=5)
check("post_review_error_random 在 [0,1]", 0.0 <= v <= 1.0, True)

# ---- risk_coverage：排序方向必须是"低分=可信=先保留"
# 4 条：y=[1,0,0,0]，score=[9,1,1,1]（第一条最高风险）
# 复核 25% → 剔除第一条 → 保留 3 条错误率 = 0/3 = 0
rc = R.risk_coverage([1, 0, 0, 0], [9, 1, 1, 1])
got = float(rc.loc[(rc["coverage"] - 0.75).abs().idxmin(), "error_rate"])
check("risk_coverage 保留下界正确", got, 0.0)
# 反例：若排序反了，coverage=0.75 会得到 1/3
check("risk_coverage 未取错侧", got < 0.34, True)

# ---- AURC：完美排序（高分=错）应显著低于随机
y = [0] * 50 + [1] * 50
perfect = list(range(50)) + list(range(100, 150))   # 前 50 条低分且正确
# 完美排序的理论值 = 0.5·(1-p) 附近（p=0.5 → ≈0.15），远低于随机 0.5
check("aurc 完美排序 < 0.2", M.aurc(y, perfect) < 0.2, True)
# 常数分数 + 打乱顺序 → AURC ≈ 总体错误率（单次抽样有方差，用固定种子）
import random
rnd = list(y)
random.Random(2024).shuffle(rnd)
check("aurc 常数分数 ≈ 总体错误率", abs(M.aurc(rnd, [1] * 100) - 0.5) < 0.08, True)

# ---- 退化检测
check("is_degenerate 常数", R.is_degenerate([1.0] * 10), True)
check("is_degenerate 非常数", R.is_degenerate([0.1, 0.2]), False)

# ---- CSV 字符串布尔值：不能把 "0" 当 True
check("risk_coverage 字符串0不是错误", M.risk_coverage(["0", "0", "1", "0"], [1, 1, 9, 1])[0][1], 0.0)
check("post_review 字符串0/1", M.post_review_error_random(["0", "0", "1", "1"], rate=0.5, seeds=1), 0.5)
check("ece 字符串命中", M.ece([0.9, 0.1], ["1", "0"], bins=2), 0.1)

# ---- 净获益：完美排序在 pt=0.5 时应为 1 - 0 - 0 = 0.5（全为错时），或至少高于随机
nb = M.net_benefit([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], threshold=0.5)
check("net_benefit 完美排序", nb, 0.5)
nb_rand = M.net_benefit([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], threshold=0.5)
check("net_benefit 全复核", nb_rand, 0.0)

print(f"\n{'全部通过' if not FAILED else '失败: ' + ', '.join(FAILED)}")
raise SystemExit(0 if not FAILED else 1)
