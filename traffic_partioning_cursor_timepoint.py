# -*- coding: utf-8 -*-
"""
使用Spark GraphFrames对单一时间点的PeMS04交通网络进行分区
- 节点数: 307（来自数据）
- 时间点: 可参数化（默认第1个，即索引0）

步骤:
1) 读取 PeMS04.npz -> 形状 (T, N, D) = (16992, 307, 3)
2) 选择 time_point 对应的切片，得到每个节点在该时刻的流量值 (N,)
3) 基于该时刻的节点值构建相似图：
   - 相似性 = 1 - 归一化绝对差，或使用高斯核相似度
   - 通过阈值或kNN构边
4) 使用GraphFrames标签传播进行分区
5) 保存CSV与可视化文件
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, desc
from graphframes import GraphFrame
import seaborn as sns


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
            .appName("Traffic Partitioning - Single TimePoint (PeMS04)") \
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

        import os
        checkpoint_dir = "/tmp/spark-checkpoint"
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        spark.sparkContext.setCheckpointDir(checkpoint_dir)

        return spark
    except Exception:
        spark = SparkSession.builder \
            .appName("Traffic Partitioning - Single TimePoint") \
            .master("local[2]") \
            .config("spark.driver.memory", "1g") \
            .getOrCreate()
        spark.sparkContext.setLogLevel("WARN")
        return spark


def load_pems04_npz(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    arr = data["data"]  # (T, N, D)
    return arr


def extract_timepoint_vector(arr_tnd: np.ndarray, time_point: int, feature_index: int) -> np.ndarray:
    T, N, D = arr_tnd.shape
    if time_point < 0 or time_point >= T:
        raise ValueError(f"time_point 超出范围: 0 <= tp < {T}")
    if feature_index < 0 or feature_index >= D:
        raise ValueError(f"feature_index 超出范围: 0 <= f < {D}")
    # (N,)
    vec = arr_tnd[time_point, :, feature_index].astype(np.float32)
    return vec


def build_similarity_from_values(values: np.ndarray, method: str = "l1_norm", sigma: float = 1.0) -> np.ndarray:
    # values: (N,)
    N = values.shape[0]
    # 归一化到[0,1]
    v_min = np.min(values)
    v_max = np.max(values)
    denom = v_max - v_min if (v_max - v_min) != 0 else 1.0
    v = (values - v_min) / denom

    if method == "l1_norm":
        # sim = 1 - |vi - vj|
        diff = np.abs(v[:, None] - v[None, :])
        sim = 1.0 - diff
    elif method == "gaussian":
        # sim = exp(- (|vi - vj|^2) / (2*sigma^2))
        diff = v[:, None] - v[None, :]
        sim = np.exp(- (diff * diff) / (2.0 * (sigma ** 2)))
    else:
        raise ValueError("未知的相似度方法")

    # 对角线置为1
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def build_graphframe_from_similarity(spark, sim: np.ndarray, threshold: float, knn: int | None):
    N = sim.shape[0]
    nodes_data = [(i,) for i in range(N)]
    nodes_df = spark.createDataFrame(nodes_data, ["id"])  # id:int

    edges = []
    if knn is not None and knn > 0:
        for i in range(N):
            # 排除自身后，选择前knn最高相似度
            idx_sorted = np.argsort(sim[i])[::-1]
            picked = 0
            for j in idx_sorted:
                if i == j:
                    continue
                edges.append((i, int(j), float(1.0 - sim[i, j])))  # weight用距离=1-sim
                picked += 1
                if picked >= knn:
                    break
    else:
        for i in range(N):
            for j in range(i + 1, N):
                if sim[i, j] >= threshold:
                    w = float(1.0 - sim[i, j])
                    edges.append((i, j, w))
                    edges.append((j, i, w))

    edges_df = spark.createDataFrame(edges, ["src", "dst", "weight"])  # src,dst:int ; weight:float
    graph = GraphFrame(nodes_df, edges_df)
    return graph


def run_label_propagation(graph: GraphFrame, max_iter: int = 10):
    res = graph.labelPropagation(maxIter=max_iter)
    # 仅使用 desc("count") 排序，避免触发不可评估的 SortOrder 表达式
    stats = res.groupBy("label").count().orderBy(desc("count"))
    return res, stats


def visualize_and_save(res_df, sim: np.ndarray, out_png: str, title: str):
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
    sns.heatmap(sim[:sample_size, :sample_size], cmap='viridis', cbar=True)
    plt.title(f'节点相似性矩阵 (前{sample_size}个节点)')
    plt.xlabel('节点ID')
    plt.ylabel('节点ID')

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
    parser = argparse.ArgumentParser(description="PeMS04 单时间点分区")
    parser.add_argument("--npz", type=str, default="PeMS_04/PeMS04.npz", help="PeMS04 npz路径")
    parser.add_argument("--time_point", type=int, default=0, help="时间点索引 [0..16991]")
    parser.add_argument("--feature", type=int, default=0, help="特征索引 [0..2]")
    parser.add_argument("--sim_method", type=str, default="l1_norm", choices=["l1_norm", "gaussian"], help="相似度方法")
    parser.add_argument("--sigma", type=float, default=0.2, help="高斯核sigma，仅在gaussian时有效")
    parser.add_argument("--threshold", type=float, default=0.7, help="相似度阈值模式下的阈值")
    parser.add_argument("--knn", type=int, default=5, help="kNN构边（>0启用，0禁用）")
    parser.add_argument("--max_iter", type=int, default=10, help="LPA最大迭代次数")
    args = parser.parse_args()

    print("=== 单时间点交通网络分区 ===")
    print(f"npz: {args.npz}")
    print(f"time_point: {args.time_point}")
    print(f"feature: {args.feature}")

    spark = setup_spark()
    try:
        arr = load_pems04_npz(args.npz)
        print(f"原始数据形状(T,N,D): {arr.shape}")
        values = extract_timepoint_vector(arr, args.time_point, args.feature)
        print(f"该时间点的节点数: {values.shape[0]}")

        sim = build_similarity_from_values(values, method=args.sim_method, sigma=args.sigma)
        print("相似性矩阵已生成")

        knn_val = args.knn if args.knn and args.knn > 0 else None
        graph = build_graphframe_from_similarity(spark, sim, threshold=args.threshold, knn=knn_val)
        print(f"图构建完成: 顶点={graph.vertices.count()}, 边={graph.edges.count()}")

        res, stats = run_label_propagation(graph, max_iter=args.max_iter)
        print("标签传播完成")
        stats.show()

        # 保存结果
        out_csv = f"traffic_partition_tp{args.time_point}.csv"
        out_stats = f"traffic_partition_tp{args.time_point}_stats.csv"
        res.toPandas().to_csv(out_csv, index=False)
        stats.toPandas().to_csv(out_stats, index=False)
        print(f"结果已保存: {out_csv}, {out_stats}")

        # 可视化
        out_png = f"traffic_partition_tp{args.time_point}.png"
        title = f"PeMS04 单时间点分区 (tp={args.time_point}, feat={args.feature})"
        visualize_and_save(res, sim, out_png, title)
        print(f"可视化已保存: {out_png}")
    finally:
        print("关闭Spark会话...")
        spark.stop()
        print("完成。")


if __name__ == "__main__":
    main()


