TOML_FILE_PATH="/mnt/workspace/huanglvjun/ClusterLLM/secrets.toml"

# MODEL_ORG="openai"
# MODEL_NAME="gpt-4o"
MODEL_ORG="vllm"
MODEL_NAME="deepseek-r1-distill-qwen-14b"
cluster_method=hdbscan_agglo
k=30

for dataset in jiangxi_0311 #banking77
do
    link_path=sampled_pair_results_${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100.json
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python predict_pairs.py \
        --dataset $dataset \
        --data_path $link_path \
        --model_name $MODEL_NAME \
        --model_org $MODEL_ORG \
        --prompt_file prompts_pair_exps_pair_v3.json \
        --temperature 0 \
        --toml_file_path  $TOML_FILE_PATH \
        --output_dir predicted_pair_results__${cluster_method}
        # --debug
done