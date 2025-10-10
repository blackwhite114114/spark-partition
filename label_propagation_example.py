import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def manual_label_propagation_example():
    """
    手动演示标签传播算法的计算过程
    """
    print("标签传播算法计算过程示例")
    print("=" * 50)
    
    # 定义一个简单的图结构（邻接表形式）
    # 节点: 0, 1, 2, 3, 4
    # 边: (0-1), (1-2), (2-3), (3-4), (0-2)
    graph = {
        0: [1, 2],
        1: [0, 2],
        2: [0, 1, 3],
        3: [2, 4],
        4: [3]
    }
    
    print("图结构:")
    for node, neighbors in graph.items():
        print(f"  节点 {node} 连接到节点 {neighbors}")
    print()
    
    # 初始化标签（每个节点初始标签为自己的ID）
    labels = {i: i for i in range(5)}
    print("初始标签分配:")
    for node, label in labels.items():
        print(f"  节点 {node} 的标签: {label}")
    print()
    
    # 执行标签传播算法（手动模拟）
    max_iterations = 4
    for iteration in range(max_iterations):
        print(f"第 {iteration + 1} 轮迭代:")
        new_labels = labels.copy()
        
        # 按随机顺序处理节点（避免顺序依赖）
        nodes_order = list(range(5))
        np.random.seed(42 + iteration)  # 固定种子以保证可重现性
        np.random.shuffle(nodes_order)
        
        for node in nodes_order:
            # 收集邻居节点的标签
            neighbor_labels = [labels[neighbor] for neighbor in graph[node]]
            
            # 选择出现频率最高的标签（如果有多个相同频率的标签，选择数值最小的）
            label_counts = Counter(neighbor_labels)
            most_common_labels = label_counts.most_common()
            max_count = most_common_labels[0][1]
            candidates = [label for label, count in most_common_labels if count == max_count]
            new_label = min(candidates)  # 选择数值最小的标签
            
            new_labels[node] = new_label
            print(f"  节点 {node}: 邻居标签 {neighbor_labels} -> 新标签 {new_label}")
        
        labels = new_labels
        print(f"  本轮结束标签: {labels}")
        print()
        
        # 检查是否收敛（标签不再变化）
        # 在这个简化示例中我们不检查收敛性，只执行固定轮数
    
    print("最终结果:")
    unique_labels = list(set(labels.values()))
    print(f"  检测到 {len(unique_labels)} 个社区: {sorted(unique_labels)}")
    
    for label in unique_labels:
        nodes_in_community = [node for node, l in labels.items() if l == label]
        print(f"  社区 {label}: 包含节点 {nodes_in_community}")
    
    return labels

def visualize_label_propagation_process():
    """
    可视化标签传播过程
    """
    # 创建一个简单的图用于可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('标签传播算法过程演示', fontsize=16)
    
    # 定义节点位置（为了可视化）
    positions = {
        0: (0, 2),
        1: (2, 2),
        2: (1, 1),
        3: (3, 0),
        4: (4, 1)
    }
    
    # 定义边
    edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
    
    # 初始状态
    ax = axes[0, 0]
    labels = {i: i for i in range(5)}
    draw_graph(ax, positions, edges, labels, "初始状态")
    
    # 第1轮迭代后
    ax = axes[0, 1]
    # 模拟一轮迭代后的结果
    labels = {0: 0, 1: 0, 2: 0, 3: 2, 4: 3}
    draw_graph(ax, positions, edges, labels, "第1轮迭代后")
    
    # 第2轮迭代后
    ax = axes[1, 0]
    labels = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    draw_graph(ax, positions, edges, labels, "第2轮迭代后")
    
    # 最终状态
    ax = axes[1, 1]
    labels = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    draw_graph(ax, positions, edges, labels, "最终状态（收敛）")
    
    plt.tight_layout()
    plt.savefig('label_propagation_process.png', dpi=300, bbox_inches='tight')
    plt.close()

def draw_graph(ax, positions, edges, labels, title):
    """
    绘制图结构
    """
    # 绘制边
    for edge in edges:
        x_coords = [positions[edge[0]][0], positions[edge[1]][0]]
        y_coords = [positions[edge[0]][1], positions[edge[1]][1]]
        ax.plot(x_coords, y_coords, 'k-', alpha=0.5, linewidth=1)
    
    # 绘制节点
    unique_labels = list(set(labels.values()))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    label_to_color = {label: colors[i] for i, label in enumerate(unique_labels)}
    
    for node, (x, y) in positions.items():
        label = labels[node]
        color = label_to_color[label]
        ax.scatter(x, y, s=1500, c=[color], edgecolors='black', linewidth=1)
        ax.text(x, y, f'{node}\n({label})', ha='center', va='center', fontsize=10, weight='bold')
    
    ax.set_title(title)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.5, 2.5)
    ax.axis('off')

def explain_real_world_example():
    """
    解释交通网络中的标签传播示例
    """
    print("交通网络中的标签传播示例")
    print("=" * 50)
    
    print("假设我们有一个包含5个交通传感器节点的路网:")
    print("  节点 0: 市中心主干道")
    print("  节点 1: 商业区附近")
    print("  节点 2: 连接市中心和住宅区的要道")
    print("  节点 3: 住宅区入口")
    print("  节点 4: 郊区道路")
    print()
    
    print("路网连接关系:")
    print("  节点 0 连接到节点 1 和 2 (市中心与商业区和住宅区连接)")
    print("  节点 1 连接到节点 0 和 2 (商业区与市中心和连接要道相邻)")
    print("  节点 2 连接到节点 0, 1, 3 (连接要道连接市中心、商业区和住宅区)")
    print("  节点 3 连接到节点 2 和 4 (住宅区连接要道和郊区)")
    print("  节点 4 连接到节点 3 (郊区道路连接住宅区)")
    print()
    
    print("标签传播过程:")
    print("1. 初始阶段: 每个节点都是独立的社区")
    print("2. 第1轮传播: 节点根据邻居标签更新自己的标签")
    print("   - 节点0观察邻居(1,2)的标签，选择出现最多的标签")
    print("   - 节点1观察邻居(0,2)的标签，选择出现最多的标签")
    print("   - 以此类推...")
    print("3. 多轮迭代后: 相似区域的节点会逐渐统一标签")
    print("4. 最终结果: 形成几个较大的交通社区")
    print()
    
    print("在交通网络中的意义:")
    print("- 同一社区的节点具有相似的交通模式")
    print("- 可用于交通信号协调优化")
    print("- 有助于识别交通瓶颈和关键节点")
    print("- 为交通预测模型提供空间分组信息")

def main():
    # 手动演示标签传播算法
    final_labels = manual_label_propagation_example()
    
    # 解释交通网络中的应用
    explain_real_world_example()
    
    # 生成可视化
    visualize_label_propagation_process()
    print("已生成可视化文件 'label_propagation_process.png'")

if __name__ == "__main__":
    main()