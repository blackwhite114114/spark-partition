import numpy as np

def build_similarity_from_values(values: np.ndarray, method: str = "l1_norm", sigma: float = 0.2) -> np.ndarray:
    """
    基于数值构建相似性矩阵
    """
    N = values.shape[0]
    v_min = np.min(values)
    v_max = np.max(values)
    denom = v_max - v_min if (v_max - v_min) != 0 else 1.0
    v = (values - v_min) / denom
    if method == "l1_norm":
        diff = np.abs(v[:, None] - v[None, :])
        sim = 1.0 - diff
    elif method == "gaussian":
        diff = v[:, None] - v[None, :]
        sim = np.exp(- (diff * diff) / (2.0 * (sigma ** 2)))
    else:
        raise ValueError("未知的相似度方法")
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)

# 创建示例数据：6个交通传感器节点在某个时间点的流量值
node_values = np.array([100, 120, 90, 200, 210, 50], dtype=float)
print("节点流量值:")
for i, val in enumerate(node_values):
    print(f"  节点{i}: {val}")

# 计算相似性矩阵
sim_matrix = build_similarity_from_values(node_values, method="l1_norm")
print(f"\n相似性矩阵 (sim):")
print(sim_matrix)

# 演示weight计算过程
print(f"\nWeight计算示例 (weight = 1.0 - similarity):")
print("节点对\t\t相似性\t\tWeight(距离)")
print("-" * 40)

# 一些具体的例子
examples = [(0, 1), (0, 3), (3, 4), (1, 5)]
for i, j in examples:
    similarity = sim_matrix[i, j]
    weight = 1.0 - similarity
    print(f"节点{i}-节点{j}\t\t{similarity:.4f}\t\t{weight:.4f}")

# 展示所有节点对的weight计算
print(f"\n完整weight矩阵 (1.0 - sim):")
weight_matrix = 1.0 - sim_matrix
print(weight_matrix)

print(f"\n解释:")
print(f"- 相似性值范围: [0, 1]，1表示完全相似，0表示完全不同")
print(f"- Weight值范围: [0, 1]，0表示完全相似，1表示完全不同")
print(f"- Weight实际上表示的是'距离'概念，相似性越高，距离越小")
print(f"- 在图中，weight用作边的权重，相似的节点之间连接权重小")