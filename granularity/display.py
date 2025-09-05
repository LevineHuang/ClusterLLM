import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import cluster
from scipy.cluster.hierarchy import dendrogram

save_path = "/mnt/workspace/huanglvjun/ClusterLLM/granularity/sampled_pair_results/banking77_embed=finetuned_s=small_k=1_multigran2-200_seed=100.json"

dataset_path = "/mnt/workspace/huanglvjun/ClusterLLM/datasets/banking77/small.jsonl"
def load_data(dataset_path):
    # data_path = f"../datasets/{args.dataset}/{args.scale}.jsonl"
    return [json.loads(l) for l in open(dataset_path, 'r')]

raw_data = load_data(dataset_path)
print(len(raw_data))



with open(save_path, "r") as f:
    data = json.load(f)

children = data["children"]
nodes = data["nodes"]
print(len(nodes['6156']))
print(len(nodes['6157']))
print(len(data["clusters"]))
print(data["clusters"][-3])

def get_cluster_labels(data, raw_data, k):
    cluster_ids = data["clusters"][-k]
    inputs = [d['input'] for d in raw_data]
    labels = [d['label'] for d in raw_data]
    res = []
    for cluster_id in cluster_ids:
        points = data["nodes"][str(cluster_id)]
        for point_idx in points:
            res.append(
                {
                    "cluster_id": cluster_id,
                    "input": inputs[point_idx],
                    "label": labels[point_idx]
                }
            )
    return res

cluster_res = get_cluster_labels(data, raw_data, 20)
# save to jsonl file
with open("cluster_res.jsonl", "w") as f:
    for d in cluster_res:
        f.write(json.dumps(d) + "\n")
            


# print(children)

def plot_dendrogram(children, num_samples, max_level=None):
    """
    绘制层次聚类的 Dendrogram，并可控制展示层次。
    
    :param children: AgglomerativeClustering 的 children_ 数组
    :param num_samples: 原始数据点数量
    :param max_level: 限制 dendrogram 的最大层次（None 表示不限制）
    """
    children = np.array(children)  # 确保是 NumPy 数组
    num_merges = len(children)  # 计算合并步骤的数量
    counts = np.zeros(num_merges)  # 创建 counts 数组

    for i, (left, right) in enumerate(children):
        count_left = counts[left - num_samples] if left >= num_samples else 1
        count_right = counts[right - num_samples] if right >= num_samples else 1
        counts[i] = count_left + count_right

    # 构造 linkage_matrix
    linkage_matrix = np.column_stack([children, np.arange(num_merges), counts]).astype(float)

    # 画 Dendrogram
    plt.figure(figsize=(10, 5))
    if max_level:
        dendrogram(linkage_matrix, labels=list(range(num_samples)), truncate_mode="level", p=max_level)
    else:
        dendrogram(linkage_matrix, labels=list(range(num_samples)))

    plt.xlabel("Sample Index")
    plt.ylabel("Cluster Distance")
    plt.title(f"Hierarchical Clustering Dendrogram (Max Level: {max_level})" if max_level else "Full Dendrogram")
    plt.show()
    # save figure
    plt.savefig("dendrogram.png")


# 示例数据
num_samples = 3080  # 初始数据点数

# plot_dendrogram(children, num_samples, 5)
