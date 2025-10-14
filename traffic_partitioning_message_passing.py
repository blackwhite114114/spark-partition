# -*- coding: utf-8 -*-
"""
基于消息传递机制的交通网络分区实现

该脚本演示了如何使用自定义消息传递机制实现交通网络分区，
而不是使用现成的标签传播算法。
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, when, collect_list, desc, size
from pyspark.sql.types import FloatType, IntegerType
from graphframes import GraphFrame
from graphframes.lib import AggregateMessages

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def setup_spark():
    """
    设置Spark会话，增加内存配置
    """
    spark = SparkSession.builder \
        .appName("TrafficPartitioningMessagePassing") \
        .config("spark.jars.packages", "graphframes:graphframes:0.8.2-spark3.1-s_2.12") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.driver.memory", "4g") \
        .config("spark.driver.maxResultSize", "2g") \
        .config("spark.executor.memory", "4g") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .getOrCreate()
    return spark


def load_pems04_npz(npz_path):
    """
    加载PeMS04.npz文件
    """
    data = np.load(npz_path)
    return data['data']  # (T, N, D)


def extract_timepoint_vector(arr, time_point, feature):
    """
    从(T,N,D)数组中提取单时间点向量(N,)
    """
    return arr[time_point, :, feature]


def read_edges_from_csv(csv_path):
    """
    从CSV文件读取边列表
    """
    edges = []
    with open(csv_path, 'r') as f:
        f.readline()  # 跳过标题行
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                src, dst = int(parts[0]), int(parts[1])
                edges.append((src, dst))
    return edges


def build_complete_traffic_graph(spark, edges):
    """
    根据原始节点和边构造完整交通路网图
    
    参数:
    - spark: SparkSession
    - edges: 原始边列表
    
    返回:
    - graph: 完整的GraphFrame图
    """
    # 收集所有节点
    all_nodes = set()
    for u, v in edges:
        all_nodes.add(u)
        all_nodes.add(v)
    
    # 创建节点DataFrame
    nodes_list = sorted(list(all_nodes))
    nodes_df = spark.createDataFrame([(node,) for node in nodes_list], ["id"])
    
    # 创建边DataFrame（无权重）
    edge_list = []
    for u, v in edges:
        edge_list.append((u, v))
        edge_list.append((v, u))  # 无向图
    
    edges_df = spark.createDataFrame(edge_list, ["src", "dst"])
    graph = GraphFrame(nodes_df, edges_df)
    return graph


def build_similarity_from_values(values, method="l1_norm", sigma=0.2):
    """
    根据节点特征值构建相似度矩阵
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


def partition_traffic_graph_by_message_passing(spark, complete_graph, sim, threshold=0.5):
    """
    基于自定义消息传递机制的交通网络分区
    
    参数:
    - spark: SparkSession
    - complete_graph: 完整交通路网图
    - sim: 相似度矩阵
    - threshold: 相似度阈值
    
    返回:
    - partition_result: 分区结果DataFrame，包含id和label列
    """
    try:
        from graphframes.lib import AggregateMessages
    except ImportError:
        raise RuntimeError("无法导入AggregateMessages，可能GraphFrames版本不支持")
    
    # 获取所有节点
    all_nodes = [row['id'] for row in complete_graph.vertices.collect()]
    
    # 为每个节点初始化分区标签（初始为节点ID本身）
    vertices_with_labels = complete_graph.vertices.withColumn("label", col("id"))
    
    # 创建带标签的图
    graph_with_labels = GraphFrame(vertices_with_labels, complete_graph.edges)
    
    # 定义用于计算相似度的UDF
    def compute_similarity(src_id, dst_id):
        if 0 <= src_id < sim.shape[0] and 0 <= dst_id < sim.shape[1]:
            return float(sim[src_id, dst_id])
        return 0.0
    
    similarity_udf = udf(compute_similarity, FloatType())
    
    # 通过消息传递来传播标签
    iteration = 0
    max_iterations = min(10, len(all_nodes))  # 设置最大迭代次数防止无限循环
    has_converged = False
    
    current_graph = graph_with_labels
    
    while iteration < max_iterations and not has_converged:
        print(f"消息传递迭代 {iteration + 1}")
        
        # 为边添加相似度信息
        edges_with_similarity = current_graph.edges.withColumn(
            "similarity",
            similarity_udf(col("src"), col("dst"))
        )
        
        # 创建带相似度的图
        graph_with_similarity = GraphFrame(current_graph.vertices, edges_with_similarity)
        
        # 定义消息发送函数：节点向邻居发送自己的标签（仅当相似度满足阈值时）
        msg_to_send = when(
            col("edge.similarity") >= threshold,
            col("src.label")
        )
        
        # 使用aggregateMessages进行消息聚合
        try:
            # 优化消息聚合，限制邻居标签数量以减少内存使用
            agg_messages = graph_with_similarity.aggregateMessages(
                collect_list(AggregateMessages.msg).alias("neighbor_labels"),
                sendToDst=msg_to_send
            )
            
            # 过滤掉空列表并限制收集的邻居标签数量，防止内存溢出
            agg_messages = agg_messages.filter(size(col("neighbor_labels")) > 0) \
                                      .withColumn("neighbor_labels", 
                                                 col("neighbor_labels").getItem(0, 50))  # 限制最多50个邻居标签
        except Exception as e:
            print(f"消息聚合失败: {e}")
            # 尝试简化版本的消息聚合
            try:
                # 使用更简单的聚合方式
                agg_messages = graph_with_similarity.aggregateMessages(
                    collect_list(AggregateMessages.msg).alias("neighbor_labels"),
                    sendToDst=when(
                        col("edge.similarity") >= threshold,
                        col("src.label")
                    ).otherwise(None)
                )
                # 限制邻居标签数量
                agg_messages = agg_messages.filter(size(col("neighbor_labels")) > 0) \
                                          .withColumn("neighbor_labels", 
                                                     col("neighbor_labels").getItem(0, 50))
            except Exception as e2:
                print(f"简化版消息聚合也失败: {e2}")
                break
        
        # 连接聚合的消息和当前顶点
        vertices_with_messages = current_graph.vertices.join(
            agg_messages,
            current_graph.vertices.id == agg_messages.id,
            "left_outer"
        ).drop(agg_messages.id) \
         .fillna({"neighbor_labels": []})  # 填充空的邻居标签列表
        
        # 定义标签更新逻辑
        def update_label(current_label, neighbor_labels):
            if neighbor_labels is None or len(neighbor_labels) == 0:
                return int(current_label)
                
            # 过滤掉None值并限制处理的邻居标签数量，防止内存问题
            valid_labels = [label for label in neighbor_labels if label is not None][:30]
            
            if not valid_labels:
                return int(current_label)
            
            # 统计邻居标签的频率
            label_counts = {}
            for label in valid_labels:
                label_int = int(label)
                label_counts[label_int] = label_counts.get(label_int, 0) + 1
            
            if not label_counts:
                return int(current_label)
                
            # 选择出现次数最多的标签，如果存在多个相同最高频次的标签，则选择数值最小的
            max_count = max(label_counts.values())
            best_labels = [label for label, count in label_counts.items() if count == max_count]
            new_label = min(best_labels)
            
            return new_label
        
        # 注册UDF
        update_label_udf = udf(update_label, IntegerType())
        
        # 更新顶点标签
        updated_vertices = vertices_with_messages.select(
            col("id"),
            update_label_udf(col("label"), col("neighbor_labels")).alias("label")
        )
        
        # 检查是否收敛（标签不再变化）
        old_labels_df = current_graph.vertices.select("id", "label")
        new_labels_df = updated_vertices.select("id", "label").alias("new")
        
        # 通过连接比较标签变化
        comparison_df = old_labels_df.join(
            new_labels_df,
            old_labels_df.id == new_labels_df.id,
            "inner"
        ).select(
            old_labels_df.id,
            old_labels_df.label.alias("old_label"),
            new_labels_df.label.alias("new_label")
        )
        
        # 计算标签变化的数量
        changed_count = comparison_df.filter(
            col("old_label") != col("new_label")
        ).count()
        
        print(f"  标签发生变化的节点数: {changed_count}")
        
        # 如果没有标签发生变化，则认为已收敛
        if changed_count == 0:
            has_converged = True
        
        # 更新图
        current_graph = GraphFrame(updated_vertices, current_graph.edges)
        iteration += 1
    
    print(f"消息传递完成，共进行 {iteration} 轮迭代，{'已收敛' if has_converged else '未收敛'}")
    return current_graph.vertices


def visualize_and_save(res_df, sim, out_png, title):
    """
    可视化并保存分区结果
    """
    data = res_df.collect()
    node_ids = [row['id'] for row in data]
    labels = [row['label'] for row in data]

    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    unique_labels = list(set(labels))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    for idx, lab in enumerate(unique_labels):
        mask = [l == lab for l in labels]
        nodes_in_partition = [node_ids[j] for j, m in enumerate(mask) if m]
        plt.scatter(nodes_in_partition, [idx] * len(nodes_in_partition), c=[colors[idx]], s=50, alpha=0.7)
    plt.xlabel('节点ID')
    plt.ylabel('分区')
    plt.title('节点分区分布')

    plt.subplot(2, 2, 2)
    part_sizes = [labels.count(lab) for lab in unique_labels]
    plt.bar(range(len(unique_labels)), part_sizes, color=colors)
    plt.xlabel('分区ID')
    plt.ylabel('节点数量')
    plt.title('各分区大小')

    plt.subplot(2, 2, 3)
    sample_size = 50 if sim.shape[0] > 50 else sim.shape[0]
    plt.imshow(sim[:sample_size, :sample_size], cmap='viridis', aspect='auto')
    plt.colorbar()
    plt.title(f'节点相似性矩阵 (前{sample_size}个节点)')
    plt.xlabel('节点ID')
    plt.ylabel('节点ID')

    # 统计摘要
    plt.subplot(2, 2, 4)
    if part_sizes:
        mx = max(part_sizes)
        mn = min(part_sizes)
        avg = sum(part_sizes) / len(part_sizes)
    else:
        mx = mn = avg = 0
    ax = plt.gca()
    ax.axis('off')
    ax.text(0.1, 0.8, f'总节点数: {len(node_ids)}', fontsize=12, transform=ax.transAxes)
    ax.text(0.1, 0.7, f'分区数量: {len(unique_labels)}', fontsize=12, transform=ax.transAxes)
    ax.text(0.1, 0.6, f'最大分区大小: {mx}', fontsize=12, transform=ax.transAxes)
    ax.text(0.1, 0.5, f'最小分区大小: {mn}', fontsize=12, transform=ax.transAxes)
    ax.text(0.1, 0.4, f'平均分区大小: {avg:.2f}', fontsize=12, transform=ax.transAxes)
    plt.title('分区统计信息')

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='/home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.npz',
                        help='PeMS04.npz 文件路径')
    parser.add_argument('--csv', type=str, default='/home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.csv',
                        help='PeMS04.csv 文件路径')
    parser.add_argument('--time_point', type=int, default=0,
                        help='时间点索引')
    parser.add_argument('--feature', type=int, default=0,
                        help='特征索引')
    parser.add_argument('--sim_method', type=str, default='l1_norm',
                        choices=['l1_norm', 'gaussian'],
                        help='相似度计算方法')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='相似度阈值')
    
    args = parser.parse_args()
    
    # 初始化Spark
    spark = setup_spark()
    
    try:
        # 读取数据
        arr = load_pems04_npz(args.npz)
        values = extract_timepoint_vector(arr, args.time_point, args.feature)
        print(f"数据形状: {arr.shape}, 时间点向量形状: {values.shape}")
        
        edges = read_edges_from_csv(args.csv)
        print(f"边数量: {len(edges)}")
        
        # 计算相似度
        sim = build_similarity_from_values(values, method=args.sim_method, sigma=0.2)
        print("相似性矩阵完成")
        
        # 构建完整图
        complete_graph = build_complete_traffic_graph(spark, edges)
        print(f"完整图构建完成: 顶点={complete_graph.vertices.count()}, 边={complete_graph.edges.count()}")
        
        # 使用基于消息传递的分区算法
        res_df = partition_traffic_graph_by_message_passing(
            spark,
            complete_graph,
            sim,
            threshold=args.threshold
        )
        
        # 显示结果
        res_data = res_df.collect()
        labels = [row['label'] for row in res_data]
        unique_labels = list(set(labels))
        print(f"分区数量: {len(unique_labels)}")
        
        # 统计各分区大小
        part_sizes = [labels.count(lab) for lab in unique_labels]
        print(f"各分区大小: {part_sizes}")
        
        # 保存结果
        base = f"tp{args.time_point}_message_passing"
        res_df.toPandas().to_csv(f"traffic_partition_{base}.csv", index=False)
        print(f"结果已保存: traffic_partition_{base}.csv")
        
        # 可视化
        out_png = f"traffic_partition_{base}.png"
        title = f"PeMS04 基于消息传递的分区 tp={args.time_point}, feat={args.feature}"
        visualize_and_save(res_df, sim, out_png, title)
        print(f"可视化已保存: {out_png}")
        
    finally:
        print("关闭Spark会话...")
        spark.stop()
        print("完成。")


if __name__ == "__main__":
    main()