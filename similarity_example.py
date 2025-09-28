import numpy as np
import matplotlib.pyplot as plt

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def cosine_similarity_numpy(X):
    """
    使用numpy计算余弦相似性
    """
    # 计算每行的L2范数
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # 避免除零
    norms = np.where(norms == 0, 1, norms)
    # 归一化
    X_normalized = X / norms
    # 计算余弦相似性
    return np.dot(X_normalized, X_normalized.T)

def compute_similarity_matrix(flow_data):
    """
    计算节点间的相似性矩阵
    使用余弦相似性来衡量交通流量模式的相似性
    """
    # 将数据重塑为 (节点数, 时间步数)
    reshaped_data = flow_data.squeeze()  # 移除最后一个维度
    print(f"计算相似性矩阵，数据形状: {reshaped_data.shape}")
    
    similarity_matrix = cosine_similarity_numpy(reshaped_data)
    
    # 将相似性转换为距离（1 - 相似性）
    distance_matrix = 1 - similarity_matrix
    
    return similarity_matrix, distance_matrix

# 创建示例数据
print("创建示例交通流量数据...")
print("假设我们有4个交通传感器节点，每个节点记录5个时间步的流量数据")

# 模拟4个节点在5个时间步的流量数据
# 节点1和节点2有相似的流量模式（逐渐增加）
# 节点3有相反的流量模式（逐渐减少）
# 节点4有独特的流量模式（波动变化）
example_data = np.array([
    [10, 20, 30, 40, 50],    # 节点1: 逐渐增加的流量
    [15, 25, 35, 45, 55],    # 节点2: 逐渐增加的流量（与节点1相似）
    [50, 40, 30, 20, 10],    # 节点3: 逐渐减少的流量（与节点1相反）
    [30, 10, 50, 20, 40]     # 节点4: 波动的流量（独特模式）
], dtype=float)

# 将数据调整为函数期望的形状 [节点数, 时间步数, 1]
flow_data = example_data[:, :, np.newaxis]
print(f"输入数据形状: {flow_data.shape}")

# 计算相似性矩阵
similarity_matrix, distance_matrix = compute_similarity_matrix(flow_data)

print("\n余弦相似性矩阵:")
print("矩阵中的值范围为[-1, 1]，1表示完全相似，-1表示完全相反，0表示无关")
print(similarity_matrix)
print(f"节点1和节点2的相似性: {similarity_matrix[0, 1]:.4f} (非常高，因为都有逐渐增加的趋势)")
print(f"节点1和节点3的相似性: {similarity_matrix[0, 3]:.4f} (较低，因为模式不同)")
print(f"节点1和节点4的相似性: {similarity_matrix[0, 3]:.4f} (负值，表示相反的趋势)")

print("\n距离矩阵:")
print("矩阵中的值范围为[0, 2]，0表示完全相似，2表示完全相反")
print(distance_matrix)

# 可视化结果
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 绘制相似性矩阵热力图
im1 = ax1.imshow(similarity_matrix, cmap='RdYlGn', vmin=-1, vmax=1)
ax1.set_title('余弦相似性矩阵')
ax1.set_xlabel('节点ID')
ax1.set_ylabel('节点ID')

# 设置刻度标签
ax1.set_xticks([0, 1, 2, 3])
ax1.set_yticks([0, 1, 2, 3])
ax1.set_xticklabels(['节点1', '节点2', '节点3', '节点4'])
ax1.set_yticklabels(['节点1', '节点2', '节点3', '节点4'])

# 在每个格子中添加数值
for i in range(4):
    for j in range(4):
        ax1.text(j, i, f'{similarity_matrix[i, j]:.2f}', 
                ha="center", va="center", color="black")

# 添加颜色条
plt.colorbar(im1, ax=ax1)

# 绘制距离矩阵热力图
im2 = ax2.imshow(distance_matrix, cmap='RdYlGn_r', vmin=0, vmax=2)
ax2.set_title('距离矩阵')
ax2.set_xlabel('节点ID')
ax2.set_ylabel('节点ID')

# 设置刻度标签
ax2.set_xticks([0, 1, 2, 3])
ax2.set_yticks([0, 1, 2, 3])
ax2.set_xticklabels(['节点1', '节点2', '节点3', '节点4'])
ax2.set_yticklabels(['节点1', '节点2', '节点3', '节点4'])

# 在每个格子中添加数值
for i in range(4):
    for j in range(4):
        ax2.text(j, i, f'{distance_matrix[i, j]:.2f}', 
                ha="center", va="center", color="black")

# 添加颜色条
plt.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.savefig('similarity_example.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n示例数据的流量模式可视化:")
# 绘制原始流量数据
plt.figure(figsize=(10, 6))
time_steps = np.arange(1, 6)  # 时间步1-5

plt.plot(time_steps, example_data[0], marker='o', label='节点1: 逐渐增加')
plt.plot(time_steps, example_data[1], marker='s', label='节点2: 逐渐增加(相似)')
plt.plot(time_steps, example_data[2], marker='^', label='节点3: 逐渐减少(相反)')
plt.plot(time_steps, example_data[3], marker='d', label='节点4: 波动变化(独特)')

plt.xlabel('时间步')
plt.ylabel('交通流量')
plt.title('各节点流量模式示例')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('flow_patterns_example.png', dpi=300, bbox_inches='tight')
plt.close()

print("已生成两个可视化文件:")
print("1. similarity_example.png - 展示相似性矩阵和距离矩阵")
print("2. flow_patterns_example.png - 展示各节点的流量模式")
print("\n通过对比可以清楚看到:")
print("- 相似性高的节点(如节点1和2)有相似的流量变化趋势")
print("- 相似性低的节点有不同的流量变化模式")
print("- 距离矩阵是相似性矩阵的反向表示(距离 = 1 - 相似性)")