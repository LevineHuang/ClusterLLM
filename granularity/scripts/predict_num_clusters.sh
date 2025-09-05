# ----- small -----
# scale=small
# for dataset in massive_intent
# do
#     for embed in finetuned
#     do
#         for k in 1
#         do
#             python predict_num_clusters.py \
#                 --dataset $dataset \
#                 --embed_method $embed \
#                 --num_data 1024 \
#                 --clustering_results sampled_pair_results/${dataset}_embed=finetuned_s=small_k=1_multigran2-200_seed=100.json \
#                 --pred_path predicted_pair_results/${dataset}_embed=finetuned_s=small_k=1_multigran2-200_seed=100-gpt-4-0314-prompts_pair_exps_pair_v3.json \
#                 --min_clusters 2 \
#                 --max_clusters 200
#         done
#     done
# done

# ----- large -----
MODEL_NAME="deepseek-r1-distill-qwen-14b"
scale=large
cluster_method=hdbscan_agglo

for dataset in jiangxi_0311 #banking77
do
    for embed in unfinetuned
    do
        for k in 30
        do
            python predict_num_clusters.py \
                --dataset $dataset \
                --embed_method $embed \
                --scale ${scale} \
                --cluster_method ${cluster_method} \
                --data_path ../datasets/$dataset/large_filter.jsonl \
                --clustering_results sampled_pair_results_${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100.json \
                --pred_path predicted_pair_results__${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100-${MODEL_NAME}-prompts_pair_exps_pair_v3.json \
                --output_dir ../datasets/$dataset/ \
                --min_clusters 200 \
                --max_clusters 400
        done
    done
done