import numpy as np
import matplotlib.pyplot as plt

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建示例数据
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)
categories = ['A', 'B', 'C', 'D', 'E']
values = [23, 45, 56, 78, 32]

# 创建一个包含多个子图的图表
fig = plt.figure(figsize=(15, 10))  # figsize=(宽度, 高度) 单位是英寸

# 1. 折线图
plt.subplot(2, 3, 1)
plt.plot(x, y1, label='sin(x)', color='blue')
plt.plot(x, y2, label='cos(x)', color='red')
plt.xlabel('X轴')
plt.ylabel('Y轴')
plt.title('折线图示例')
plt.legend()
plt.grid(True)

# 2. 散点图
plt.subplot(2, 3, 2)
scatter_x = np.random.randn(100)
scatter_y = np.random.randn(100)
colors = np.random.rand(100)
plt.scatter(scatter_x, scatter_y, c=colors, cmap='viridis', alpha=0.7)
plt.xlabel('X轴')
plt.ylabel('Y轴')
plt.title('散点图示例')
plt.colorbar()

# 3. 柱状图
plt.subplot(2, 3, 3)
bars = plt.bar(categories, values, color=['red', 'green', 'blue', 'orange', 'purple'])
plt.xlabel('类别')
plt.ylabel('值')
plt.title('柱状图示例')
# 在柱子上添加数值标签
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
             str(value), ha='center', va='bottom')

# 4. 饼图
plt.subplot(2, 3, 4)
plt.pie(values, labels=categories, autopct='%1.1f%%', startangle=90)
plt.title('饼图示例')

# 5. 直方图
plt.subplot(2, 3, 5)
data = np.random.normal(100, 15, 1000)  # 正态分布数据
plt.hist(data, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
plt.xlabel('值')
plt.ylabel('频率')
plt.title('直方图示例')
plt.axvline(np.mean(data), color='red', linestyle='--', 
            label=f'平均值: {np.mean(data):.2f}')
plt.legend()

# 6. 填充图
plt.subplot(2, 3, 6)
plt.fill_between(x, y1, 0, alpha=0.3, color='blue', label='sin(x)填充')
plt.fill_between(x, y2, 0, alpha=0.3, color='red', label='cos(x)填充')
plt.xlabel('X轴')
plt.ylabel('Y轴')
plt.title('填充图示例')
plt.legend()

# 调整子图间距
plt.tight_layout()

# 保存图像
plt.savefig('matplotlib_demo.png', dpi=300, bbox_inches='tight')
plt.close()

print("matplotlib示例图表已生成并保存为 'matplotlib_demo.png'")
print("\nMatplotlib 是 Python 中最流行的数据可视化库之一:")
print("1. 它可以创建各种类型的图表，如折线图、散点图、柱状图、饼图、直方图等")
print("2. 支持高度定制化，可以控制图表的每个细节")
print("3. 能够生成出版质量的图表，支持多种输出格式(PNG, PDF, SVG等)")
print("4. 与NumPy、Pandas等科学计算库无缝集成")
print("5. 在数据科学、机器学习、学术研究等领域广泛应用")

print("\n在我们的交通流量预测项目中，matplotlib主要用于:")
print("- 可视化交通流量数据的分布和趋势")
print("- 展示模型预测结果与实际值的对比")
print("- 绘制交通网络分区结果")
print("- 显示相似性矩阵等中间计算结果")