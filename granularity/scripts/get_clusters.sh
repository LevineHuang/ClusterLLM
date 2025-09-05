# ===== original embedding =====
model_path="/mnt/workspace/pretrain_model/multilingual-e5-large-instruct"
# model_path="/mnt/workspace/pretrain_model/qwen2/qwen/gte-Qwen2-7B-instruct"
# model_path="/mnt/workspace/pretrain_model/Linq-AI-Research/Linq-Embed-Mistral"
# get the model_name form model_path
model_name=$(basename $model_path)
cluster_method="Agglomerative"
scale=large
d="67.0"

for dataset in jiangxi_0311 #banking77
do
    for k in 20
    do
        python get_clusters.py \
            --dataset $dataset \
            --data_path ../datasets/${dataset}/${scale}.jsonl \
            --feat_path ../datasets/${dataset}/${scale}_embeds_${model_name}.hdf5 \
            --scale $scale \
            --embed_method $model_name \
            --cluster_method $cluster_method \
            --k $k \
            --output_file ../datasets/${dataset}/embed_${model_name}_clusters_${cluster_method}_${k}.json \
            --seed 100
    done
done

# scale=large
# embed_method=finetuned
# d="67.0"
# for dataset in banking77
# do
#     for k in 1 3
#     do
#         python sample_pairs_large.py \
#             --dataset $dataset \
#             --data_path ../datasets/${dataset}/${scale}.jsonl \
#             --feat_path ../perspective/2_finetune/checkpoints/finetune-pretrain-1024-gpt-noprior-large/instructor-large-${dataset}-d=${d}-epoch=15/checkpoint-3840/${scale}_embeds.hdf5 \
#             --scale $scale \
#             --embed_method $embed_method \
#             --k $k \
#             --out_dir sampled_pair_results \
#             --min_clusters 2 \
#             --max_clusters 200 \
#             --seed 100
#     done
# done
