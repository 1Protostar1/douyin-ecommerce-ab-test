"""第 1 步参考实现：确定性分流（hash 分桶）
================================================
作用：把一串 user_id 稳定地分到 control（对照组）/ treatment（实验组）两组。

核心思想（三步走）：
  1) 用 md5 把字符串 "seed:user_id" 变成一个固定的大整数
     —— 同一个 (seed, user_id) 永远得到同一个数（确定性、可复现）
  2) 对这个大整数 % 10000，得到一个 0 ~ 9999 的"桶号"
     —— 桶号近似均匀铺满 0~9999，所以按比例切分就能得到任意比例的两组
  3) 桶号落在前 split*10000 个 → 实验组，否则对照组

为什么不用 Python 内置的 hash()？
  —— hash() 为了安全，每次启动 Python 都会重新随机化（PYTHONHASHSEED）。
     同一段代码连跑两次，结果很可能不一样，不满足"可复现"这个硬要求。
  —— md5 是密码学哈希，跨进程、跨机器、跨时间都稳定，做分流盐值最合适。
"""


import hashlib


def hash_bucket(user_ids, seed="douyin-2026"):
    """把每个 user_id 映射成一个 [0, 10000) 的整数桶号。

    参数:
        user_ids: 可迭代的用户 ID（整数或字符串都行，内部都会转成字符串拼 seed）
        seed:     分流盐值，默认 "douyin-2026"。换一个实验就换一个 seed，
                 桶的整体分布就会变，互不干扰。
    返回:
        list，长度和 user_ids 一致，每个元素是 0~9999 的整数。
    """
    buckets = []
    for uid in user_ids:
        # ① 把 seed 和 uid 拼成一个字符串，再编码成字节（md5 只吃字节）
        raw = f"{seed}:{uid}".encode("utf-8")

        # ② md5 摘要是 16 字节；[:8] 取前 8 字节（64 位）就够了
        digest = hashlib.md5(raw).digest()[:8]

        # ③ 把 8 字节当成一个大整数（"big" = 高位在前）；% 10000 压到 0~9999
        bucket = int.from_bytes(digest, "big") % 10000

        buckets.append(bucket)
    return buckets


def assign_groups(user_ids, split=0.5, seed="douyin-2026"):
    """按桶号把用户切成两组（默认 50/50，也可任意比例）。

    参数:
        user_ids: 可迭代的用户 ID
        split:    实验组(target)占比，默认 0.5
        seed:     分流盐值
    返回:
        与输入顺序对齐的 list，元素是 "control" / "treatment"。
    """
    buckets = hash_bucket(user_ids, seed=seed)

    # 阈值 = split * 10000。
    # 例如 split=0.5 → 阈值 5000，约一半的桶（0~4999）进实验组；
    #      split=0.3 → 阈值 3000，约 30% 进实验组。
    threshold = split * 10000
    groups = ["treatment" if b < threshold else "control" for b in buckets]
    return groups


# ------------------- 下面这段只在直接运行本文件时才执行 -------------------
# 目的：用最直观的方式验证"比例对 + 可复现"。
if __name__ == "__main__":
    ids = list(range(1, 20001))          # 模拟 2 万个用户（id 从 1 到 20000）

    g = assign_groups(ids)
    n_trt = g.count("treatment")
    n_ctrl = g.count("control")
    print(f"实验组: {n_trt}  对照组: {n_ctrl}  实际占比: {n_trt / (n_trt + n_ctrl):.4f}")

    # 可复现性：一模一样的输入再跑一次，结果必须逐位相同
    g2 = assign_groups(ids)
    print("是否可复现（两次结果一致）:", g == g2)
