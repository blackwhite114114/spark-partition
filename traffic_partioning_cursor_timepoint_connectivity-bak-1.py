# -*- coding: utf-8 -*-
"""
单时间点 + 连通性约束 的交通网络分区（PeMS04）

思路：
- 初始化：为每个节点分配一个初始标签（使用节点ID本身）
- 特征添加：将相似度矩阵中的信息作为节点特征添加到图中
- 消息聚合：
   - 在边上计算节点间的相似度
   - 使用GraphFrames的标签传播算法进行分区
   - 回退机制：如果标签传播失败，则回退到基于相似度阈值的简单连接方案

使用示例：
python traffic_partioning_cursor_timepoint_connectivity.py \
  --npz PeMS_04/PeMS04.npz \
  --csv PeMS_04/PeMS04.csv \
  --time_point 0 --feature 0 --sim_method l1_norm --knn 5 --max_iter 10

  python /home/hadoop/GCN_predict-Pytorch/traffic_partioning_cursor_timepoint_connectivity.py \
  --npz /home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.npz \
  --csv /home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.csv \
  --time_point 0 --feature 0 --sim_method l1_norm --knn 5 --max_iter 10
"""


import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql.functions import desc, col, when, collect_list, udf
from pyspark.sql.types import FloatType, IntegerType
from graphframes import GraphFrame


plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def setup_spark():
    try:
        try:
            spark = SparkSession.getActiveSession()
            if spark:
                spark.stop()
        except:
            pass

        spark = SparkSession.builder \
            .appName("Traffic Partitioning - TimePoint with Connectivity") \
            .master("local[*]") \
            .config("spark.jars.packages", "graphframes:graphframes:0.8.3-spark3.5-s_2.13") \
            .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse") \
            .config("spark.driver.host", "localhost") \
            .config("spark.driver.bindAddress", "127.0.0.1") \
            .config("spark.driver.memory", "2g") \
            .config("spark.executor.memory", "2g") \
            .config("spark.sql.adaptive.enabled", "false") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
            .getOrCreate()

        spark.sparkContext.setLogLevel("WARN")
        spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoint")
        return spark
    except Exception:
        spark = SparkSession.builder.appName("Traffic Partitioning").master("local[2]").getOrCreate()
        spark.sparkContext.setLogLevel("WARN")
        return spark


def load_pems04_npz(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    return data["data"]  # (T,N,D)


def extract_timepoint_vector(arr_tnd: np.ndarray, time_point: int, feature_index: int) -> np.ndarray:
    T, N, D = arr_tnd.shape
    if time_point < 0 or time_point >= T:
        raise ValueError(f"time_point 超出范围: 0 <= tp < {T}")
    if feature_index < 0 or feature_index >= D:
        raise ValueError(f"feature_index 超出范围: 0 <= f < {D}")
    return arr_tnd[time_point, :, feature_index].astype(np.float32)  # (N,)


def read_edges_from_csv(csv_path: str) -> list[tuple[int, int]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"not found: {csv_path}")
    edges: list[tuple[int, int]] = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        lower = [h.strip().lower() for h in header]
        def pick(*cands):
            for c in cands:
                if c in lower:
                    return lower.index(c)
            return None
        i_from = pick('from','src','u')
        i_to   = pick('to','dst','v')
        if i_from is None or i_to is None:
            raise ValueError(f"edge cols not found in header: {header}")
        for row in reader:
            if not row or len(row) <= max(i_from, i_to):
                continue
            try:
                u = int(row[i_from]); v = int(row[i_to])
            except Exception:
                continue
            if u == v:
                continue
            edges.append((u, v))
    return edges


def build_complete_traffic_graph(spark, edges: list[tuple[int, int]]):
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


def partition_traffic_graph_by_expansion(spark, complete_graph, sim: np.ndarray, threshold: float, max_subgraph_size: int = None):
    """
    基于节点逐步扩展的交通子图分割算法
    
    参数:
    - spark: SparkSession
    - complete_graph: 完整交通路网图
    - sim: 相似度矩阵
    - threshold: 相似度阈值
    - max_subgraph_size: 子图最大节点数，None表示无限制
    
    返回:
    - partition_result: 分区结果DataFrame，包含id和label列
    """
    # 获取所有节点
    all_nodes = [row['id'] for row in complete_graph.vertices.collect()]

    
    # 构建邻接表
    adj_list = defaultdict(set)
    edges = complete_graph.edges.collect()
    for edge in edges:
        src, dst = edge['src'], edge['dst']
        adj_list[src].add(dst)
    
    # 未访问节点集合
    unvisited = set(all_nodes)
    partition_data = []  # 存储(id, label)对
    subgraph_id = 0
    
    # 当还有未访问节点时继续
    while unvisited:
        # 任选一个未访问节点作为种子
        seed = unvisited.pop()
        visited_nodes = {seed}
        frontier = {seed}
        
        # 从种子节点开始扩展
        while frontier and (max_subgraph_size is None or len(visited_nodes) < max_subgraph_size):
            next_frontier = set()
            for node in frontier:
                # 检查邻居节点
                for neighbor in adj_list[node]:
                    # 如果邻居未访问且满足相似度阈值
                    if neighbor in unvisited and sim[node, neighbor] >= threshold:
                        # 添加到当前子图
                        visited_nodes.add(neighbor)
                        unvisited.remove(neighbor)
                        next_frontier.add(neighbor)
            
            frontier = next_frontier
            # 如果没有新的节点可以添加，则停止扩展
            if not frontier:
                break
        
        # 为当前子图的所有节点分配标签
        for node in visited_nodes:
            partition_data.append((node, subgraph_id))
        
        subgraph_id += 1
    
    # 创建分区结果DataFrame
    partition_df = spark.createDataFrame(partition_data, ["id", "label"])
    return partition_df


def partition_traffic_graph_by_message_aggregation(spark, complete_graph, sim: np.ndarray, threshold: float, max_subgraph_size: int = None):
    """
    基于消息聚合的交通子图分割算法
    
    参数:
    - spark: SparkSession
    - complete_graph: 完整交通路网图
    - sim: 相似度矩阵
    - threshold: 相似度阈值
    - max_subgraph_size: 子图最大节点数，None表示无限制
    
    返回:
    - partition_result: 分区结果DataFrame，包含id和label列
    """
    from pyspark.sql.functions import col, when, collect_list, struct
    from pyspark.sql.types import FloatType
    
    # 获取所有节点
    all_nodes = [row['id'] for row in complete_graph.vertices.collect()]
    n_nodes = len(all_nodes)
    
    # 为每个节点添加流量特征
    # 将相似度矩阵转换为节点特征（这里使用对角线值作为节点特征）
    node_features = [(node_id, float(sim[node_id, node_id]) if node_id < sim.shape[0] and node_id < sim.shape[1] else 0.0) 
                     for node_id in all_nodes]
    features_df = spark.createDataFrame(node_features, ["id", "feature"])
    
    # 将特征添加到顶点
    vertices_with_features = complete_graph.vertices.join(features_df, "id", "left_outer").fillna(0.0)
    
    # 创建带特征的图
    graph_with_features = GraphFrame(vertices_with_features, complete_graph.edges)
    
    # 定义用于计算相似度的UDF
    def compute_similarity(src_id, dst_id):
        if 0 <= src_id < sim.shape[0] and 0 <= dst_id < sim.shape[1]:
            return float(sim[src_id, dst_id])
        return 0.0
    
    similarity_udf = udf(compute_similarity, FloatType())
    
    # 通过边连接添加相似度信息
    edges_with_similarity = complete_graph.edges.withColumn(
        "similarity",
        similarity_udf(col("src"), col("dst"))
    )
    
    # 创建带相似度的图
    graph_with_similarity = GraphFrame(vertices_with_features, edges_with_similarity)
    
    # 使用标签传播算法进行分区
    # 标签传播本质上也是一种消息传递机制
    try:
        result = graph_with_similarity.labelPropagation(maxIter=5)
        return result.select("id", "label")
    except Exception as e:
        print(f"标签传播失败: {e}")
        # 如果标签传播失败，回退到基于相似度的简单分区
        
        # 根据相似度和阈值创建边
        filtered_edges = []
        edges = complete_graph.edges.collect()
        
        for edge in edges:
            src, dst = edge['src'], edge['dst']
            if src < sim.shape[0] and dst < sim.shape[1] and sim[src, dst] >= threshold:
                filtered_edges.append((src, dst))
                if (dst, src) not in filtered_edges:  # 确保无向图
                    filtered_edges.append((dst, src))
        
        # 为连接的节点分配相同标签
        node_labels = {}
        current_label = 0
        
        # 初始化每个节点的标签为其自身ID
        for node_id in all_nodes:
            node_labels[node_id] = node_id
            
        # 根据连接关系更新标签
        for src, dst in filtered_edges:
            if node_labels[src] != node_labels[dst]:
                # 选择较小的标签作为统一标签
                min_label = min(node_labels[src], node_labels[dst])
                max_label = max(node_labels[src], node_labels[dst])
                for node_id in all_nodes:
                    if node_labels[node_id] == max_label:
                        node_labels[node_id] = min_label
        
        # 转换为分区数据
        partition_data = [(node_id, label) for node_id, label in node_labels.items()]
        partition_df = spark.createDataFrame(partition_data, ["id", "label"])
        return partition_df


def build_similarity_from_values(values: np.ndarray, method: str = "l1_norm", sigma: float = 0.2) -> np.ndarray:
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



def visualize_and_save(res_df, sim: np.ndarray, out_png: str, title: str):
    data = res_df.collect()
    node_ids = [row['id'] for row in data]
    labels = [row['label'] for row in data]

    plt.figure(figsize=(15, 10))
    # 分区散点
    plt.subplot(2, 2, 1)
    unique_labels = list(set(labels))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    for idx, lab in enumerate(unique_labels):
        mask = [l == lab for l in labels]
        nodes_in_partition = [node_ids[j] for j, m in enumerate(mask) if m]
        plt.scatter(nodes_in_partition, [idx] * len(nodes_in_partition), c=[colors[idx]], s=50, alpha=0.7)
    plt.xlabel('节点ID'); plt.ylabel('分区'); plt.title('节点分区分布')

    # 分区大小柱状
    plt.subplot(2, 2, 2)
    part_sizes = [labels.count(lab) for lab in unique_labels]
    plt.bar(range(len(unique_labels)), part_sizes, color=colors)
    plt.xlabel('分区ID'); plt.ylabel('节点数量'); plt.title('各分区大小')

    # 相似性热力（前10）
    plt.subplot(2, 2, 3)
    sample_size = 10 if sim.shape[0] > 50 else sim.shape[0]
    sns.heatmap(sim[:sample_size, :sample_size], cmap='viridis', cbar=True)
    plt.title(f'节点相似性矩阵 (前{sample_size}个节点)'); plt.xlabel('节点ID'); plt.ylabel('节点ID')

    # 统计摘要
    plt.subplot(2, 2, 4)
    if part_sizes:
        mx = max(part_sizes); mn = min(part_sizes); avg = sum(part_sizes) / len(part_sizes)
    else:
        mx = mn = avg = 0
    ax = plt.gca(); ax.axis('off')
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


def main(args=None):
    # 如果没有提供args，则解析命令行参数
    if args is None:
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
        parser.add_argument('--max_subgraph_size', type=int, default=None,
                            help='子图最大节点数')
        parser.add_argument('--algorithm', type=str, default='message_aggregation',
        # parser.add_argument('--algorithm', type=str, default='expansion',
                            choices=['message_aggregation', 'expansion'],
                            help='使用的分区算法')
        args = parser.parse_args()
    
    # 初始化Spark
    spark = setup_spark()
    
    # 读取数据
    arr = load_pems04_npz(args.npz)
    values = extract_timepoint_vector(arr, args.time_point, args.feature)
    edges = read_edges_from_csv(args.csv)
    
    # 计算相似度
    sim = build_similarity_from_values(values, method=args.sim_method, sigma=0.2)
    
    # 构建完整图
    complete_graph = build_complete_traffic_graph(spark, edges)
    
    # 根据选择的算法进行分区
    if args.algorithm == 'message_aggregation':
        res_df = partition_traffic_graph_by_message_aggregation(
            spark, 
            complete_graph, 
            sim, 
            threshold=args.threshold,
            max_subgraph_size=args.max_subgraph_size
        )
    else:  # expansion algorithm
        res_df = partition_traffic_graph_by_expansion(
            spark, 
            complete_graph, 
            sim, 
            threshold=args.threshold,
            max_subgraph_size=args.max_subgraph_size
        )
    
    # 显示结果
    res_data = res_df.collect()
    labels = [row['label'] for row in res_data]
    unique_labels = list(set(labels))
    print(f"分区数量: {len(unique_labels)}")
    
    # 统计各分区大小
    from pyspark.sql.functions import desc
    stats = res_df.groupBy("label").count().orderBy(desc("count"))
    print("\n各分区大小:")
    stats.show()
    
    # 显示前100个节点的分区情况
    print("\n前100个节点的分区情况:")
    res_df.orderBy("id").limit(100).show()
    
    # 可视化结果
    out_png = f"分区结果_{args.algorithm}_{args.sim_method}_阈值{args.threshold}.png"
    visualize_and_save(res_df, sim, out_png, f"{args.algorithm}分区结果 (阈值={args.threshold})")
    print(f"结果已保存到 {out_png}")
    
    spark.stop()


if __name__ == "__main__":
    main()
