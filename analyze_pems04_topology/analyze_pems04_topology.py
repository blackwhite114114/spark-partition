# -*- coding: utf-8 -*-
"""
分析 PeMS04 路网 CSV 的连通组件（子网）信息。

功能：
- 读取 CSV（列名可为 from/to 或 src/dst 或 u/v），构建无向图
- 统计节点数、边数、连通组件数量
- 输出组件规模前若干名，以及规模分布汇总
- 可选将每个组件的节点列表导出为 CSV

用法示例：
python analyze_pems04_topology.py \
  --csv /home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.csv \
  --topk 10 \
  --export_components comps.csv


python3 /home/hadoop/GCN_predict-Pytorch/analyze_pems04_topology.py \
  --csv /home/hadoop/GCN_predict-Pytorch/PeMS_04/PeMS04.csv \
  --topk 10 \
  --plot \
  --export_components /home/hadoop/GCN_predict-Pytorch/pems04_components.csv

"""
import argparse
import csv
import os
from collections import Counter
import matplotlib.pyplot as plt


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

        i_from = pick('from', 'src', 'u')
        i_to = pick('to', 'dst', 'v')
        if i_from is None or i_to is None:
            raise ValueError(f"edge cols not found in header: {header}")

        for row in reader:
            if not row or len(row) <= max(i_from, i_to):
                continue
            try:
                u = int(row[i_from])
                v = int(row[i_to])
            except Exception:
                continue
            if u == v:
                continue
            edges.append((u, v))
    return edges


def compute_connected_components(edges: list[tuple[int, int]]):
    # 邻接表
    adj: dict[int, set[int]] = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    nodes = set(adj.keys())
    seen: set[int] = set()
    components: list[list[int]] = []

    for s in list(nodes):
        if s in seen:
            continue
        stack = [s]
        comp: list[int] = []
        seen.add(s)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj.get(x, ()): 
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        components.append(comp)

    return components, nodes, len(edges)


def main():
    parser = argparse.ArgumentParser(description="Analyze PeMS04 CSV topology (connected components)")
    parser.add_argument("--csv", type=str, default="PeMS_04/PeMS04.csv", help="CSV 路径")
    parser.add_argument("--topk", type=int, default=10, help="显示组件规模 TopK")
    parser.add_argument("--export_components", type=str, default="", help="导出每个组件节点列表的 CSV 文件路径，可选")
    parser.add_argument("--plot", action="store_true", help="生成可视化图片（组件规模柱状图与饼图）")
    args = parser.parse_args()

    edges = read_edges_from_csv(args.csv)
    components, nodes, edge_count = compute_connected_components(edges)
    sizes = sorted([len(c) for c in components], reverse=True)

    print(f"Nodes: {len(nodes)}, Edges: {edge_count}, Connected components: {len(components)}")
    print("Top {} component sizes:".format(args.topk), sizes[:args.topk])

    cnt = Counter(sizes)
    top_size_counts = sorted(cnt.items(), key=lambda x: -x[0])[:args.topk]
    print("Size -> count (top by size):", top_size_counts)

    if args.export_components:
        out = args.export_components
        with open(out, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(["component_id", "size", "nodes"])
            # 组件按规模降序输出
            for cid, comp in enumerate(sorted(components, key=lambda c: -len(c))):
                wr.writerow([cid, len(comp), " ".join(map(str, sorted(comp)))])
        print(f"Components exported to: {out}")

    if args.plot:
        # 组件规模柱状图（按规模降序）
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(sizes)), sizes, color="#4C78A8")
        plt.xlabel("组件索引（按规模降序）")
        plt.ylabel("节点数量")
        plt.title("PeMS04 连通组件规模分布（柱状图）")
        plt.tight_layout()
        bar_path = "pems04_components_bar.png"
        plt.savefig(bar_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {bar_path}")

        # 组件规模饼图（若组件过多，仅显示前20，其余合并为 Others）
        max_pie = 20
        show_sizes = sizes[:max_pie]
        if len(sizes) > max_pie:
            show_sizes.append(sum(sizes[max_pie:]))
            labels = [f"C{i}" for i in range(len(sizes[:max_pie]))] + ["Others"]
        else:
            labels = [f"C{i}" for i in range(len(sizes))]
        plt.figure(figsize=(7, 7))
        plt.pie(show_sizes, labels=labels, autopct='%1.1f%%', startangle=140)
        plt.title("PeMS04 连通组件规模占比（饼图）")
        pie_path = "pems04_components_pie.png"
        plt.savefig(pie_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {pie_path}")


if __name__ == "__main__":
    main()


