import numpy as np
import matplotlib.pyplot as plt

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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

# 创建示例数据
print("创建示例数据...")
print("假设我们有6个交通传感器节点，在某个时间点的流量值如下:")

# 模拟6个节点在某个时间点的流量值
node_values = np.array([100, 120, 90, 200, 210, 50], dtype=float)
node_names = [f'节点{i+1}({val})' for i, val in enumerate(node_values)]

print(f"原始流量值: {node_values}")
print("(数值越大表示该节点的交通流量越大)")

# 使用L1范数方法计算相似性矩阵
print("\n使用L1范数方法计算相似性矩阵:")
sim_l1 = build_similarity_from_values(node_values, method="l1_norm")

print("归一化后的值:")
normalized_values = (node_values - np.min(node_values)) / (np.max(node_values) - np.min(node_values))
print(f"归一化后: {normalized_values}")

print("\n相似性矩阵 (L1范数方法):")
print("矩阵中的值范围为[0, 1]，1表示完全相似，0表示完全不同")
print(sim_l1)

# 使用高斯方法计算相似性矩阵
print("\n使用高斯方法计算相似性矩阵 (sigma=0.2):")
sim_gaussian = build_similarity_from_values(node_values, method="gaussian", sigma=0.2)

print("\n相似性矩阵 (高斯方法):")
print("矩阵中的值范围为[0, 1]，1表示完全相似，接近0表示完全不同")
print(sim_gaussian)

# 可视化结果
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

# 绘制原始值的条形图
ax1.bar(range(len(node_values)), node_values, color='skyblue')
ax1.set_title('各节点流量值')
ax1.set_xlabel('节点')
ax1.set_ylabel('流量值')
ax1.set_xticks(range(len(node_values)))
ax1.set_xticklabels([f'节点{i+1}' for i in range(len(node_values))])
for i, v in enumerate(node_values):
    ax1.text(i, v + 5, str(int(v)), ha='center', va='bottom')

# 绘制L1范数相似性矩阵热力图
im1 = ax2.imshow(sim_l1, cmap='RdYlGn')
ax2.set_title('L1范数相似性矩阵')
ax2.set_xlabel('节点ID')
ax2.set_ylabel('节点ID')

# 设置刻度标签
ax2.set_xticks(range(len(node_values)))
ax2.set_yticks(range(len(node_values)))
ax2.set_xticklabels([f'节点{i+1}' for i in range(len(node_values))])
ax2.set_yticklabels([f'节点{i+1}' for i in range(len(node_values))])

# 在每个格子中添加数值
for i in range(len(node_values)):
    for j in range(len(node_values)):
        ax2.text(j, i, f'{sim_l1[i, j]:.2f}', 
                ha="center", va="center", color="black", fontsize=9)

# 添加颜色条
plt.colorbar(im1, ax=ax2)

# 绘制高斯相似性矩阵热力图
im2 = ax3.imshow(sim_gaussian, cmap='RdYlGn')
ax3.set_title('高斯相似性矩阵')
ax3.set_xlabel('节点ID')
ax3.set_ylabel('节点ID')

# 设置刻度标签
ax3.set_xticks(range(len(node_values)))
ax3.set_yticks(range(len(node_values)))
ax3.set_xticklabels([f'节点{i+1}' for i in range(len(node_values))])
ax3.set_yticklabels([f'节点{i+1}' for i in range(len(node_values))])

# 在每个格子中添加数值
for i in range(len(node_values)):
    for j in range(len(node_values)):
        ax3.text(j, i, f'{sim_gaussian[i, j]:.2f}', 
                ha="center", va="center", color="black", fontsize=9)

# 添加颜色条
plt.colorbar(im2, ax=ax3)

plt.tight_layout()
plt.savefig('similarity_values_example.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n示例说明:")
print("1. 节点1(100)和节点2(120)流量值接近，相似性高")
print("2. 节点4(200)和节点5(210)流量值接近，相似性高")
print("3. 节点3(90)和节点6(50)流量值差异大，相似性低")
print("4. L1范数方法基于绝对差值计算相似性")
print("5. 高斯方法基于指数衰减计算相似性，对差异更敏感")

# 详细比较两种方法
print("\n详细比较两种方法:")
print("节点对\t\tL1范数\t\t高斯方法")
print("------------------------------------------------")
for i in range(len(node_values)):
    for j in range(i+1, len(node_values)):
        print(f"节点{i+1}-{j+1}\t\t{sim_l1[i,j]:.4f}\t\t{sim_gaussian[i,j]:.4f}")

print("\n已生成可视化文件 'similarity_values_example.png'")
print("该文件包含三个图表:")
print("1. 各节点流量值的条形图")
print("2. L1范数方法的相似性矩阵")
print("3. 高斯方法的相似性矩阵")