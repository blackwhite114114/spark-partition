# -*- coding: utf-8 -*-
"""
使用Spark GraphFrames进行交通网络分区分析 - 基于PeMS04数据集
该程序将对交通网络进行标签传播算法分区，识别交通分区
参考dataView.py处理PeMS04数据
"""

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from graphframes import GraphFrame
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_similarity

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def setup_spark():
    """
    设置Spark会话
    """
    try:
        # 停止任何现有的Spark会话
        try:
            spark = SparkSession.getActiveSession()
            if spark:
                spark.stop()
        except:
            pass
        
        spark = SparkSession.builder \
            .appName("Traffic Partitioning with GraphFrames - PeMS04") \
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
        
        # 设置日志级别以减少输出
        spark.sparkContext.setLogLevel("WARN")
        
        # 创建检查点目录
        import os
        checkpoint_dir = "/tmp/spark-checkpoint"
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        spark.sparkContext.setCheckpointDir(checkpoint_dir)
        
        return spark
        
    except Exception as e:
        print(f"Spark初始化失败: {e}")
        print("尝试使用简化配置...")
        
        # 简化配置重试
        spark = SparkSession.builder \
            .appName("Traffic Partitioning") \
            .master("local[2]") \
            .config("spark.driver.memory", "1g") \
            .getOrCreate()
        
        spark.sparkContext.setLogLevel("WARN")
        return spark

def get_flow_data(file_name):
    """
    从PeMS04数据文件中获取交通流量数据
    参考dataView.py的get_flow函数
    """
    flow_data = np.load(file_name)
    print("数据文件包含的键:", [key for key in flow_data.keys()])
    
    print('原始数据形状:', flow_data["data"].shape)  # (16992, 307, 3)
    # 转换数据格式: [T, N, D] -> [N, T, D]，并只取第一个特征
    flow_data = flow_data['data'].transpose([1, 0, 2])[:,:,0][:,:,np.newaxis]
    print('处理后数据形状:', flow_data.shape)  # (307, 16992, 1)
    
    return flow_data

def pre_process_data(data, norm_dim):
    """
    预处理数据，进行归一化
    参考dataView.py的pre_process_data函数
    """
    def normalize_base(data, norm_dim):
        max_data = np.max(data, axis=norm_dim, keepdims=True)
        min_data = np.min(data, axis=norm_dim, keepdims=True)
        return max_data, min_data
    
    def normalize_data(max_data, min_data, data):
        mid = min_data
        base = max_data - min_data
        normalized_data = (data - mid) / base
        return normalized_data
    
    norm_base = normalize_base(data, norm_dim)
    norm_data = normalize_data(norm_base[0], norm_base[1], data)
    
    return norm_base, norm_data

def compute_similarity_matrix(flow_data):
    """
    计算节点间的相似性矩阵
    使用余弦相似性来衡量交通流量模式的相似性
    """
    # 将数据重塑为 (节点数, 时间步数)
    reshaped_data = flow_data.squeeze()  # 移除最后一个维度
    print(f"计算相似性矩阵，数据形状: {reshaped_data.shape}")
    
    # 使用numpy计算余弦相似性
    def cosine_similarity_numpy(X):
        # 计算每行的L2范数
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        # 避免除零
        norms = np.where(norms == 0, 1, norms)
        # 归一化
        X_normalized = X / norms
        # 计算余弦相似性
        return np.dot(X_normalized, X_normalized.T)
    
    similarity_matrix = cosine_similarity_numpy(reshaped_data)
    
    # 将相似性转换为距离（1 - 相似性）
    distance_matrix = 1 - similarity_matrix
    
    return similarity_matrix, distance_matrix

def create_graph_from_pems04(spark, flow_data, similarity_threshold=0.7):
    """
    基于PeMS04数据创建交通网络图
    使用交通流量相似性构建边
    """
    print("基于PeMS04数据创建交通网络图...")
    
    # 计算相似性矩阵
    similarity_matrix, distance_matrix = compute_similarity_matrix(flow_data)
    
    # 创建节点DataFrame
    num_nodes = flow_data.shape[0]
    nodes_data = [(i,) for i in range(num_nodes)]
    nodes_df = spark.createDataFrame(nodes_data, ["id"])
    
    # 基于相似性创建边
    edges_data = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            similarity = similarity_matrix[i, j]
            if similarity > similarity_threshold:
                # 使用距离作为权重（距离越小，连接越强）
                weight = distance_matrix[i, j]
                edges_data.append((i, j, float(weight)))
                edges_data.append((j, i, float(weight)))  # 无向图，添加反向边
    
    print(f"创建了 {len(edges_data)} 条边，相似性阈值: {similarity_threshold}")
    
    # 如果边太少，降低阈值
    if len(edges_data) < num_nodes:
        print("边数量太少，降低相似性阈值到0.5")
        similarity_threshold = 0.5
        edges_data = []
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                similarity = similarity_matrix[i, j]
                if similarity > similarity_threshold:
                    weight = distance_matrix[i, j]
                    edges_data.append((i, j, float(weight)))
                    edges_data.append((j, i, float(weight)))
        print(f"重新创建了 {len(edges_data)} 条边")
    
    # 如果仍然边太少，使用k-近邻方法
    if len(edges_data) < num_nodes * 2:
        print("使用k-近邻方法创建边")
        k = 5  # 每个节点连接到最相似的k个节点
        edges_data = []
        for i in range(num_nodes):
            # 找到与节点i最相似的k个节点
            similarities = similarity_matrix[i, :]
            top_k_indices = np.argsort(similarities)[-k-1:-1]  # 排除自己
            for j in top_k_indices:
                if i != j:
                    weight = distance_matrix[i, j]
                    edges_data.append((i, int(j), float(weight)))
        print(f"k-近邻方法创建了 {len(edges_data)} 条边")
    
    # 创建边DataFrame
    edges_df = spark.createDataFrame(edges_data, ["src", "dst", "weight"])
    
    # 创建GraphFrame
    graph = GraphFrame(nodes_df, edges_df)
    
    return graph, similarity_matrix

def analyze_network_structure(graph):
    """
    分析网络结构
    """
    print("\n=== 网络结构分析 ===")
    print(f"节点数量: {graph.vertices.count()}")
    print(f"边数量: {graph.edges.count()}")
    
    # 计算节点度数统计
    degrees = graph.degrees
    print("\n节点度数统计:")
    degrees.describe().show()
    
    # 找出度数最高的节点
    print("度数最高的10个节点:")
    degrees.orderBy(desc("degree")).limit(10).show()
    
    return degrees

def label_propagation_partitioning(graph, max_iter=10):
    """
    使用标签传播算法进行交通网络分区
    """
    print(f"\n=== 标签传播分区算法 (最大迭代次数: {max_iter}) ===")
    
    try:
        # 使用标签传播算法
        lpa_result = graph.labelPropagation(maxIter=max_iter)
        
        # 显示分区数量
        num_partitions = lpa_result.select("label").distinct().count()
        print(f"检测到的分区数量: {num_partitions}")
        
        # 显示分区结果统计
        print("分区大小统计:")
        partition_stats = lpa_result.groupBy("label").count().orderBy("count", ascending=False)
        partition_stats.show()
        
        # 显示每个分区的节点（限制显示数量）
        print("各分区的节点（前50个）:")
        lpa_result.orderBy("label", "id").show(50)
        
        return lpa_result, partition_stats
        
    except Exception as e:
        print(f"标签传播算法执行失败: {e}")
        return None, None

def connected_components_analysis(graph):
    """
    连通组件分析作为备选方法
    """
    print("\n=== 连通组件分析 ===")
    
    try:
        cc_result = graph.connectedComponents()
        
        # 显示连通组件统计
        num_components = cc_result.select("component").distinct().count()
        print(f"连通组件数量: {num_components}")
        
        print("连通组件大小统计:")
        cc_stats = cc_result.groupBy("component").count().orderBy("count", ascending=False)
        cc_stats.show()
        
        return cc_result, cc_stats
        
    except Exception as e:
        print(f"连通组件分析失败: {e}")
        return None, None

def visualize_partitioning_results(partitioned_nodes, similarity_matrix, title="PeMS04交通网络分区结果"):
    """
    可视化分区结果
    """
    try:
        # 收集数据到本地
        data = partitioned_nodes.collect()
        
        # 提取节点ID和分区标签
        node_ids = [row['id'] for row in data]
        labels = [row['label'] for row in data]
        
        # 创建分区可视化图
        plt.figure(figsize=(15, 10))
        
        # 子图1: 分区散点图
        plt.subplot(2, 2, 1)
        unique_labels = list(set(labels))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = [l == label for l in labels]
            nodes_in_partition = [node_ids[j] for j, m in enumerate(mask) if m]
            plt.scatter(nodes_in_partition, [i]*len(nodes_in_partition), 
                       c=[colors[i]], label=f'分区 {label}', s=50, alpha=0.7)
        
        plt.xlabel('节点ID')
        plt.ylabel('分区')
        plt.title('节点分区分布')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 子图2: 分区大小柱状图
        plt.subplot(2, 2, 2)
        partition_sizes = [labels.count(label) for label in unique_labels]
        plt.bar(range(len(unique_labels)), partition_sizes, color=colors)
        plt.xlabel('分区ID')
        plt.ylabel('节点数量')
        plt.title('各分区大小')
        plt.xticks(range(len(unique_labels)), [f'分区{label}' for label in unique_labels], rotation=45)
        
        # 子图3: 相似性矩阵热力图（采样显示）
        plt.subplot(2, 2, 3)
        # 为了可视化，只显示前50个节点的相似性
        sample_size = 50 if similarity_matrix.shape[0] > 50 else similarity_matrix.shape[0]
        sample_matrix = similarity_matrix[:sample_size, :sample_size]
        sns.heatmap(sample_matrix, cmap='viridis', cbar=True)
        plt.title(f'节点相似性矩阵 (前{sample_size}个节点)')
        plt.xlabel('节点ID')
        plt.ylabel('节点ID')
        
        # 子图4: 分区统计信息
        plt.subplot(2, 2, 4)
        plt.text(0.1, 0.8, f'总节点数: {len(node_ids)}', fontsize=12, transform=plt.gca().transAxes)
        plt.text(0.1, 0.7, f'分区数量: {len(unique_labels)}', fontsize=12, transform=plt.gca().transAxes)
        
        # 使用Python内置函数而不是被PySpark覆盖的函数
        if partition_sizes:
            max_size = sorted(partition_sizes)[-1]  # 最大值
            min_size = sorted(partition_sizes)[0]   # 最小值
            total = 0
            for size in partition_sizes:
                total += size
            avg_size = total / len(partition_sizes)  # 平均值
        else:
            max_size = min_size = avg_size = 0
            
        plt.text(0.1, 0.6, f'最大分区大小: {max_size}', fontsize=12, transform=plt.gca().transAxes)
        plt.text(0.1, 0.5, f'最小分区大小: {min_size}', fontsize=12, transform=plt.gca().transAxes)
        plt.text(0.1, 0.4, f'平均分区大小: {avg_size:.2f}', fontsize=12, transform=plt.gca().transAxes)
        plt.axis('off')
        plt.title('分区统计信息')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.savefig('traffic_partitioning_cursor_result.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"分区结果可视化已保存到 'traffic_partitioning_cursor_result.png'")
        
    except Exception as e:
        print(f"可视化过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

def save_results(partitioned_nodes, partition_stats, output_file="traffic_partitioning_cursor_results.csv"):
    """
    保存分区结果到文件
    """
    try:
        # 将结果转换为Pandas DataFrame并保存
        partition_df = partitioned_nodes.toPandas()
        partition_df.to_csv(output_file, index=False)
        print(f"分区结果已保存到 {output_file}")
        
        # 保存分区统计信息
        stats_file = "traffic_partitioning_cursor_stats.csv"
        stats_df = partition_stats.toPandas()
        stats_df.to_csv(stats_file, index=False)
        print(f"分区统计信息已保存到 {stats_file}")
        
    except Exception as e:
        print(f"保存结果时发生错误: {e}")

def main():
    """
    主函数
    """
    print("=== PeMS04交通网络分区分析程序 ===")
    print("使用Spark GraphFrames和标签传播算法")
    
    # 设置Spark会话
    print("\n1. 设置Spark会话...")
    spark = setup_spark()
    
    try:
        # 加载和预处理PeMS04数据
        print("\n2. 加载PeMS04交通流量数据...")
        flow_data = get_flow_data("PeMS_04/PeMS04.npz")
        
        print("\n3. 数据预处理...")
        norm_base, norm_data = pre_process_data(flow_data, norm_dim=1)
        print(f"归一化后数据形状: {norm_data.shape}")
        
        # 创建交通网络图
        print("\n4. 基于交通流量相似性创建网络图...")
        graph, similarity_matrix = create_graph_from_pems04(spark, norm_data, similarity_threshold=0.6)
        
        # 分析网络结构
        print("\n5. 分析网络结构...")
        degrees = analyze_network_structure(graph)
        
        # 执行标签传播分区
        print("\n6. 执行标签传播分区算法...")
        lpa_result, partition_stats = label_propagation_partitioning(graph, max_iter=10)
        
        if lpa_result is not None:
            # 可视化结果
            print("\n7. 生成可视化结果...")
            visualize_partitioning_results(lpa_result, similarity_matrix, 
                                         "PeMS04交通网络标签传播分区结果")
            
            # 保存结果
            print("\n8. 保存分区结果...")
            save_results(lpa_result, partition_stats)
            
        else:
            # 如果标签传播失败，尝试连通组件分析
            print("\n7. 标签传播失败，尝试连通组件分析...")
            cc_result, cc_stats = connected_components_analysis(graph)
            
            if cc_result is not None:
                print("\n8. 生成连通组件可视化结果...")
                visualize_partitioning_results(cc_result, similarity_matrix, 
                                             "PeMS04交通网络连通组件分析结果")
                save_results(cc_result, cc_stats, "traffic_partitioning_cursor_cc_results.csv")
        
        print("\n=== 程序执行完成 ===")
        print("交通网络分区分析已完成，结果文件已生成。")
        
    except Exception as e:
        print(f"\n程序执行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 关闭Spark会话
        print("\n关闭Spark会话...")
        spark.stop()
        print("程序结束。")

if __name__ == "__main__":
    main()
