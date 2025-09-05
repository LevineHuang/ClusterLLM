# instead of looking at just the closest
# we look at pairs in multiple granularities
import os
import json
import stat
import h5py
import argparse
import random
from litellm import encoding
import numpy as np
import pandas as pd
from copy import deepcopy
import math

from sklearn.cluster import AgglomerativeClustering
from hdbscan import HDBSCAN

def load_data(args):
    # data_path = f"../datasets/{args.dataset}/{args.scale}.jsonl"
    return [json.loads(l) for l in open(args.data_path, 'r', encoding='utf-8')]

def load_feat(args):
    feat_path = args.feat_path
    with h5py.File(feat_path, 'r') as f:
        X = f['embeds']
        X = np.asarray(X)
    return X

def generate(args):
    os.makedirs(args.out_dir, exist_ok=True)
    # save_path = f"{args.out_dir}/{args.dataset}_embed={args.embed_method}_n={args.num_data}_m={args.max_query}_multigran{args.min_clusters}-{args.max_clusters}_seed={args.seed}.json"
    save_path = f"{args.out_dir}/{args.dataset}_embed={args.embed_method}_s={args.scale}_k={args.k}_multigran{args.min_clusters}-{args.max_clusters}_seed={args.seed}.json"
    print(save_path)
    random.seed(args.seed)
    np.random.seed(args.seed)

    status = {}
    data = load_data(args)
    inp = [d['input'] for d in data]
    # for analyzing purpose only
    # labels = [d['label'] for d in data]
    X = load_feat(args)

    clusterer = HDBSCAN(
                min_cluster_size=3, min_samples=2, cluster_selection_method='eom',
                approx_min_span_tree=False,
                cluster_selection_epsilon=0.1,
                core_dist_n_jobs=16,
                ).fit(X)
    labels = clusterer.labels_
    probs = clusterer.probabilities_
    # add labels to the input data
    for i in range(len(labels)):
        data[i]['label'] = labels[i]
        data[i]['prob'] = probs[i]

    # save data to csv file
    output_file = save_path.replace('.json', '.xlsx')
    df = pd.DataFrame(data)
    df.to_excel(output_file, index=False)

    # save stats of hdbscan
    status.update(
        {
            "num_data_all": len(data),
            "num_cluster_hdbscan": len(labels)-1,
        }
    )
    # filter df by label != -1
    data = [d for i, d in enumerate(data) if labels[i] != -1]
    # X:np.asarray
    X = X[labels != -1]
    
    # save data to jsonl file
    with open(args.data_path.replace('.jsonl', '_filter.jsonl'), 'w', encoding='utf-8') as f:
        for line in data:
            json.dump({k: line[k] for k in ("task", "input", "unique_id")}, f, ensure_ascii=False) 
            f.write('\n') 
    
    # import jsonlines
    # with jsonlines.open("data.jsonl", mode="w") as writer:
    #     for d in data:
    #         writer.write({k: d[k] for k in ("task", "input", "unique_id")})
    
    # save X to hdf5 file
    with h5py.File(args.feat_path.replace('.hdf5', '_filter.hdf5'), 'w') as f:
        dset = f.create_dataset("embeds", data=X.tolist())
    print(f"Saved embeds to {args.feat_path.replace('.hdf5', '_filter.hdf5')}")    

    # Step2
    clustering = AgglomerativeClustering().fit(X)
    children = clustering.children_

    nodes = {idx: [idx] for idx in range(len(data))}
    cnt = len(data)
    clusters = []
    cur_clusters = list(range(len(data)))
    for child in children:
        nodes[cnt] = nodes[child[0]] + nodes[child[1]]

        cur_clusters.remove(child[0])
        cur_clusters.remove(child[1])
        cur_clusters.append(cnt)

        clusters.append(deepcopy(cur_clusters))
        cnt += 1
    
    # rerank examples according to distance to cluster center
    for idx in nodes:
        if len(nodes[idx]) <= 2:
            continue
        cur_embeds = X[nodes[idx]]
        cur_center = np.mean(cur_embeds, axis=0)
        cur_dists = ((cur_embeds - cur_center[None, :]) ** 2).sum(axis=-1)
        nodes[idx] = [nodes[idx][i] for i in np.argsort(cur_dists)]
    
    # 根据hdbscan聚类结果中的族数(去除噪声外)，按设置的缩放比例，动态确定min_clusters和max_clusters的值；
    # 如果人工设置了min_clusters和max_clusters，则采用设置的min_clusters和max_clusters的值。
    num_clusters = len(set(labels)) - 1
    if num_clusters <= 1:
        min_clusters = 1
        max_clusters = 1
    else:
        min_clusters = math.ceil(num_clusters * args.scale_ratio) 
        max_clusters = math.ceil(num_clusters * args.scale_ratio)
    if args.min_clusters == -1:
        args.min_clusters = min_clusters
    if args.max_clusters == -1:
        args.max_clusters = max_clusters
    
    all_test_pairs = []
    # while len(all_test_pairs) < args.max_query:
    for _ in range(args.k):
        # order = list(range(args.min_clusters, args.max_clusters))
        # random.shuffle(order)
        # for step in order:
        for step in range(args.min_clusters, args.max_clusters):
            cls_idx1, cls_idx2 = children[-step] # look for the child before current step
            cls1 = nodes[cls_idx1]
            cls2 = nodes[cls_idx2]
            idx1 = random.choice(cls1)
            idx2 = random.choice(cls2)
            # p = (idx1, idx2)
            p = tuple(sorted([idx1, idx2]))
            if p not in all_test_pairs:
                all_test_pairs.append((p, step))
                # if len(all_test_pairs) >= args.max_query:
                #     break
    

    test_inputs = []
    for pair in all_test_pairs:
        ((p1, p2), step) = pair
        if random.random() > 0.5:
            input_txt = "句子 1: " + inp[p1] + "\n句子 2: " + inp[p2]
            # for analyzing purpose
            # if labels[p1] == labels[p2]:
            #     output = "Yes"
            # else:
            #     output = "No"
            output = "None"
            test_inputs.append({
                "input": input_txt,
                "output": output,
                "options": ['Yes', 'No'],
                "task": args.dataset,
                "sent1_idx": int(p1),
                "sent2_idx": int(p2),
                "num_clusters": int(step)
            })
        else:
            input_txt = "句子 1: " + inp[p2] + "\n句子 2: " + inp[p1]
            # for analyzing purpose
            # if labels[p1] == labels[p2]:
            #     output = "Yes"
            # else:
            #     output = "No"
            output = "None"
            test_inputs.append({
                "input": input_txt,
                "output": output,
                "options": ['Yes', 'No'],
                "task": args.dataset,
                "sent1_idx": int(p1),
                "sent2_idx": int(p2),
                "num_clusters": int(step)
            })
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump({
            "test_inputs": test_inputs,
            "clusters": clusters,
            "nodes": nodes,
            "children": children.tolist()
        }, f, ensure_ascii=False, indent=2)
    
    status.update(
        {
            "num_data_agglo": len(data),
            "num_data_noise": status['num_data_all']-len(data),
            "noise_ratio": round(1-len(data)/status['num_data_all'], 2),
            "min_clusters": min_clusters,
            "max_clusters": max_clusters,
            "num_test_pairs": len(all_test_pairs),
        }
    )
    # save status to josn file
    with open(os.path.join(args.out_dir, 'status.json'), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--embed_method", type=str, default='instructor')
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--feat_path", type=str, required=True)
    # parser.add_argument("--num_data", type=int, default=1024)
    parser.add_argument("--scale", default="small", type=str)
    parser.add_argument("--k", type=int, default=1,
                        help="# of times to sample from a pair of clusters")
    parser.add_argument("--output_dir", default="links", type=str)
    parser.add_argument("--cluster_method", type=str, default="hdbscan")
    parser.add_argument("--min_clusters", default=-1, type=int)
    parser.add_argument("--max_clusters", default=-1, type=int)
    parser.add_argument("--seed", type=int, default=100)

    args = parser.parse_args()
    generate(args)
