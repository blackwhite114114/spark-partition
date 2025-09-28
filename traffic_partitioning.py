# -*- coding: utf-8 -*-
"""
使用Spark GraphFrames进行交通网络分区分析
该程序将对交通网络进行社区检测，识别交通分区
"""

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from graphframes import GraphFrame
import matplotlib.pyplot as plt
import seaborn as sns

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def setup_spark():
    """
    设置Spark会话
    """
    spark = SparkSession.builder \
        .appName("Traffic Partitioning with GraphFrames") \
        .master("local[*]") \
        .config("spark.jars.packages", "graphframes:graphframes:0.8.3-spark3.5-s_2.13") \
        .config("spark.sql.warehouse.dir", "/tmp") \
        .config("spark.driver.host", "localhost") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .getOrCreate()
    
    # 设置日志级别以减少输出
    spark.sparkContext.setLogLevel("WARN")
    
    # 设置检查点目录
    spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoint")
    
    return spark

def load_traffic_network(spark):
    """
    加载交通路网数据
    :param spark: SparkSession
    :return: graph
    """
    # 加载路网结构数据
    edges_df = spark.read.option("header", "true").csv("/home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.csv")
    edges_df = edges_df.withColumn("src", col("from").cast("int")) \
                       .withColumn("dst", col("to").cast("int")) \
                       .withColumn("weight", col("cost").cast("float")) \
                       .select("src", "dst", "weight")
    
    # 从边数据中提取节点
    nodes_from_src = edges_df.select(col("src").alias("id"))
    nodes_from_dst = edges_df.select(col("dst").alias("id"))
    nodes_df = nodes_from_src.union(nodes_from_dst).distinct()
    
    # 创建GraphFrame
    graph = GraphFrame(nodes_df, edges_df)
    
    return graph

def create_sample_network(spark):
    """
    创建一个示例交通网络用于演示
    :param spark: SparkSession
    :return: graph
    """
    # 创建示例节点 (代表交通传感器或路口)
    nodes_data = [(i,) for i in range(20)]
    nodes_df = spark.createDataFrame(nodes_data, ["id"])
    
    # 创建示例边 (代表道路连接)
    # 设计几个相对独立的区域
    edges_data = [
        # 区域1: 节点 0-5
        (0, 1, 2.0), (1, 2, 1.5), (2, 3, 1.8), (3, 4, 2.2), (4, 5, 1.7),
        (0, 2, 2.5), (1, 3, 2.3), (2, 4, 2.1), (3, 5, 2.4),
        
        # 区域2: 节点 6-11
        (6, 7, 1.9), (7, 8, 2.0), (8, 9, 1.6), (9, 10, 2.1), (10, 11, 1.8),
        (6, 8, 2.6), (7, 9, 2.3), (8, 10, 2.2), (9, 11, 2.5),
        
        # 区域3: 节点 12-19
        (12, 13, 2.2), (13, 14, 1.7), (14, 15, 2.0), (15, 16, 1.9), 
        (16, 17, 2.3), (17, 18, 1.8), (18, 19, 2.1), (12, 14, 2.4),
        (13, 15, 2.6), (14, 16, 2.2), (15, 17, 2.0), (16, 18, 2.5), (17, 19, 2.3),
        
        # 区域间连接 (较弱的连接)
        (5, 6, 5.0),   # 区域1和区域2之间的连接
        (11, 12, 5.5)  # 区域2和区域3之间的连接
    ]
    
    edges_df = spark.createDataFrame(edges_data, ["src", "dst", "weight"])
    
    # 创建GraphFrame
    graph = GraphFrame(nodes_df, edges_df)
    
    return graph

def analyze_network_structure(graph):
    """
    分析网络结构
    :param graph: GraphFrame
    """
    print("=== 网络结构分析 ===")
    print(f"节点数量: {graph.vertices.count()}")
    print(f"边数量: {graph.edges.count()}")
    
    # 计算节点度数统计
    degrees = graph.degrees
    print("\n节点度数统计:")
    degrees.describe().show()
    
    # 找出度数最高的节点
    print("度数最高的5个节点:")
    degrees.orderBy(desc("degree")).limit(5).show()

def detect_communities(graph):
    """
    使用连通组件算法检测社区(分区)
    :param graph: GraphFrame
    :return: 带有社区标签的节点DataFrame
    """
    print("\n=== 社区检测 ===")
    
    # 使用连通组件算法检测社区
    cc = graph.connectedComponents()
    
    # 显示社区分布
    print("社区分布:")
    cc.groupBy("component").count().orderBy("component").show()
    
    # 显示每个社区的节点
    print("各社区的节点:")
    cc.orderBy("component", "id").show(100)
    
    return cc

def label_propagation_partitioning(graph, max_iter=5):
    """
    使用标签传播算法进行分区
    :param graph: GraphFrame
    :param max_iter: 最大迭代次数
    :return: 分区结果
    """
    print(f"\n=== 标签传播分区 (最大迭代次数: {max_iter}) ===")
    
    # 使用标签传播算法
    lpa = graph.labelPropagation(maxIter=max_iter)
    
    # 显示分区数量
    num_partitions = lpa.select("label").distinct().count()
    print(f"分区数量: {num_partitions}")
    
    # 显示分区结果
    print("分区结果统计:")
    lpa.groupBy("label").count().orderBy("label").show()
    
    # 显示每个分区的节点
    print("各分区的节点:")
    lpa.orderBy("label", "id").show(100)
    
    return lpa

def pagerank_analysis(graph, max_iter=10):
    """
    使用PageRank算法分析节点重要性
    :param graph: GraphFrame
    :param max_iter: 最大迭代次数
    :return: PageRank结果
    """
    print(f"\n=== PageRank分析 (最大迭代次数: {max_iter}) ===")
    
    # 计算PageRank值 (使用边的权重作为转换概率)
    pagerank = graph.pageRank(resetProbability=0.15, maxIter=max_iter)
    
    # 显示PageRank最高的节点
    print("PageRank最高的10个节点:")
    pagerank.vertices.select("id", "pagerank").orderBy(desc("pagerank")).limit(10).show()
    
    return pagerank

def visualize_partitioning_results(partitioned_nodes, title="交通网络分区结果"):
    """
    可视化分区结果
    :param partitioned_nodes: 包含分区标签的节点DataFrame
    :param title: 图表标题
    """
    # 收集数据到本地进行可视化
    data = partitioned_nodes.collect()
    
    # 提取节点ID和对应的分区标签
    node_ids = [row['id'] for row in data]
    labels = [row['label'] for row in data]
    
    # 创建散点图显示分区
    plt.figure(figsize=(66, 10))
    # 使用hsv颜色映射支持更多分区
    scatter = plt.scatter(node_ids, [1]*len(node_ids), c=labels, cmap='hsv', s=100, alpha=0.7)
    plt.xlabel('节点ID')
    plt.title(title)
    plt.yticks([])  # 隐藏y轴刻度
    
    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('分区标签')
    
    # 为每个节点添加标签
    for i, (node_id, label) in enumerate(zip(node_ids, labels)):
        # 只显示每10个节点中的一个标签
        if node_id % 10 == 0:
            plt.annotate(str(node_id), (node_id, 1), xytext=(0, 10), 
                        textcoords='offset points', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('traffic_partitioning_result.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"分区结果已保存到 'traffic_partitioning_result.png'")

def main():
    """
    主函数
    """
    print("设置Spark会话...")
    spark = setup_spark()
    
    try:
        print("加载交通网络数据...")
        # 尝试加载真实数据，如果失败则使用示例数据
        try:
            graph = load_traffic_network(spark)
            print("成功加载真实交通网络数据")
        except Exception as e:
            print(f"加载真实数据失败: {e}")
            print("使用示例交通网络数据...")
            graph = create_sample_network(spark)
        
        # 分析网络结构
        analyze_network_structure(graph)
        
        # 社区检测
        community_result = detect_communities(graph)
        
        # 标签传播分区
        partition_result = label_propagation_partitioning(graph, max_iter=5)
        
        # PageRank分析
        pagerank_result = pagerank_analysis(graph, max_iter=10)
        
        # 可视化分区结果
        visualize_partitioning_results(partition_result, "交通网络标签传播分区结果")
        
        print("\n=== 分区分析完成 ===")
        print("程序执行成功，结果已保存。")
        
    except Exception as e:
        print(f"程序执行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 关闭Spark会话
        spark.stop()
        print("Spark会话已关闭。")

if __name__ == "__main__":
    main()