# -*- coding: utf-8 -*-
"""
单时间点 + 连通性约束 的交通网络分区（PeMS04）

思路：
- 读取 PeMS04.npz -> (T,N,D)，取单一时间点向量 (N,)
- 读取 PeMS04.csv -> 道路拓扑（from,to,可选cost）
- 计算无向连通组件，将节点划分为若干组件
- 仅在“同一连通组件”内部，用节点值相似度（l1/gaussian + kNN/阈值）构边
- 使用 GraphFrames 标签传播分区，保存结果与可视化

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
from pyspark.sql.functions import desc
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


def build_graph_with_connectivity(spark, sim: np.ndarray, edges: list[tuple[int, int]], threshold: float):
    N = sim.shape[0]
    nodes_df = spark.createDataFrame([(i,) for i in range(N)], ["id"])
    edges_set = set(edges)  # 转换为集合以提高查询效率
    edges_list = []

    # 阈值：仅在直接连接的节点间建立边
    for i, j in edges_set:
        # 检查节点是否直接相连且相似度满足阈值
        if sim[i, j] >= threshold:
            w = float(1.0 - sim[i, j])
            edges_list.append((i, j, w))
            edges_list.append((j, i, w))

    edges_df = spark.createDataFrame(edges_list, ["src", "dst", "weight"])
    graph = GraphFrame(nodes_df, edges_df)
    return graph


def build_subgraphs_from_seed_expansion(spark, edges: list[tuple[int, int]], sim: np.ndarray, threshold: float, max_nodes_per_subgraph: int = None):
    """
    基于种子节点逐步扩展构建子图
    
    参数:
    - spark: SparkSession
    - edges: 原始边列表
    - sim: 相似度矩阵
    - threshold: 相似度阈值
    - max_nodes_per_subgraph: 每个子图最大节点数，None表示无限制
    
    返回:
    - subgraphs: 子图列表，每个元素为(node_list, edge_list)
    """
    # 构建邻接表
    adj = defaultdict(set)
    all_nodes = set()
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
        all_nodes.add(u)
        all_nodes.add(v)
    
    # 未访问节点集合
    unvisited = set(all_nodes)
    subgraphs = []
    subgraph_id = 0
    
    # 当还有未访问节点时继续
    while unvisited:
        # 任选一个未访问节点作为种子
        seed = unvisited.pop()
        visited_nodes = {seed}
        subgraph_edges = []
        frontier = {seed}
        
        # 从种子节点开始扩展
        while frontier and (max_nodes_per_subgraph is None or len(visited_nodes) < max_nodes_per_subgraph):
            next_frontier = set()
            for node in frontier:
                # 检查邻居节点
                for neighbor in adj[node]:
                    # 如果邻居未访问且满足相似度阈值
                    if neighbor in unvisited and sim[node, neighbor] >= threshold:
                        # 添加到当前子图
                        visited_nodes.add(neighbor)
                        unvisited.remove(neighbor)
                        next_frontier.add(neighbor)
                        # 添加边
                        subgraph_edges.append((node, neighbor, float(sim[node, neighbor])))
                        subgraph_edges.append((neighbor, node, float(sim[node, neighbor])))  # 无向图
            
            frontier = next_frontier
            # 如果没有新的节点可以添加，则停止扩展
            if not frontier:
                break
        
        # 创建子图
        if visited_nodes:
            subgraphs.append({
                'id': subgraph_id,
                'nodes': list(visited_nodes),
                'edges': subgraph_edges
            })
            subgraph_id += 1
    
    return subgraphs


def create_partition_dataframe(spark, subgraphs):
    """
    将子图列表转换为分区DataFrame
    """
    partition_data = []
    for subgraph in subgraphs:
        for node in subgraph['nodes']:
            partition_data.append((node, subgraph['id']))
    
    return spark.createDataFrame(partition_data, ["id", "label"])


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

    # 相似性热力（前50）
    plt.subplot(2, 2, 3)
    sample_size = 50 if sim.shape[0] > 50 else sim.shape[0]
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


def main():
    parser = argparse.ArgumentParser(description="PeMS04 单时间点分区（仅组件内建边）")
    parser.add_argument("--npz", type=str, default="PeMS_04/PeMS04.npz", help="PeMS04 npz路径")
    parser.add_argument("--csv", type=str, default="PeMS_04/PeMS04.csv", help="PeMS04 csv路径（道路拓扑）")
    parser.add_argument("--time_point", type=int, default=0, help="时间点索引 [0..16991]")
    parser.add_argument("--feature", type=int, default=0, help="特征索引 [0..2]")
    parser.add_argument("--sim_method", type=str, default="l1_norm", choices=["l1_norm", "gaussian"], help="相似度方法")
    parser.add_argument("--sigma", type=float, default=0.2, help="高斯核sigma，仅在gaussian时有效")
    parser.add_argument("--threshold", type=float, default=0.7, help="相似度阈值（阈值模式）")
    # parser.add_argument("--knn", type=int, default=5, help="kNN构边（>0启用，0禁用）")
    parser.add_argument("--max_iter", type=int, default=10, help="LPA最大迭代次数")
    args = parser.parse_args()

    print("=== 单时间点 + 连通性约束 分区 ===")
    print(f"npz: {args.npz}")
    print(f"csv: {args.csv}")
    print(f"time_point: {args.time_point}, feature: {args.feature}")

    spark = setup_spark()
    try:
        arr = load_pems04_npz(args.npz)
        values = extract_timepoint_vector(arr, args.time_point, args.feature)
        print(f"数据: T,N,D={arr.shape}, timepoint 向量形状={values.shape}")

        edges = read_edges_from_csv(args.csv)
<<<<<<< Updated upstream
        # 移除compute_components调用，因为我们直接使用edges进行物理连接检查
=======
        print(f"读取到的边数量: {len(edges)}")
>>>>>>> Stashed changes

        sim = build_similarity_from_values(values, method=args.sim_method, sigma=args.sigma)
        print("相似性矩阵完成")

<<<<<<< Updated upstream
        graph = build_graph_with_connectivity(spark, sim, edges, threshold=args.threshold)
        print(f"图构建完成: 顶点={graph.vertices.count()}, 边={graph.edges.count()}")

        res = graph.labelPropagation(maxIter=args.max_iter)
=======
        # 使用基于种子节点扩展的方法构建子图
        subgraphs = build_subgraphs_from_seed_expansion(spark, edges, sim, threshold=args.threshold)
        print(f"构建完成，共 {len(subgraphs)} 个子图")
        
        # 创建分区结果DataFrame
        res = create_partition_dataframe(spark, subgraphs)
        
>>>>>>> Stashed changes
        stats = res.groupBy("label").count().orderBy(desc("count"))
        print("分区统计：")
        stats.show()

        # 保存
        base = f"tp{args.time_point}_conn"
        res.toPandas().to_csv(f"traffic_partition_{base}.csv", index=False)
        stats.toPandas().to_csv(f"traffic_partition_{base}_stats.csv", index=False)
        print(f"结果已保存: traffic_partition_{base}.csv, traffic_partition_{base}_stats.csv")

        # 可视化
        out_png = f"traffic_partition_{base}.png"
        title = f"PeMS04 单时间点分区(组件内建边) tp={args.time_point}, feat={args.feature}"
        visualize_and_save(res, sim, out_png, title)
        print(f"可视化已保存: {out_png}")
    finally:
        print("关闭Spark会话...")
        spark.stop()
        print("完成。")


if __name__ == "__main__":
    main()





