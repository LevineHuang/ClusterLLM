PROJ_DIR="./"
Dataset="jiangxi_0311"

TOML_FILE_PATH="/mnt/workspace/huanglvjun/ClusterLLM/secrets.toml"
embedding_model_path="/mnt/workspace/pretrain_model/BAAI/bge-large-zh-v1.5"
enbedding_model_name=$(basename $embedding_model_path)

MODEL_ORG="vllm"
judge_model_path="/mnt/workspace/pretrain_model/qwen2/qwen/Qwen2.5-14B-Instruct"
judge_model_name=$(basename $judge_model_path)


scale=large
embed_method=unfinetuned
cluster_method=hdbscan_agglo
k=30 # sample counts for each cluster level
min_clusters=-1  # -1:auto determined by scale_ratio
max_clusters=-1  # -1:auto determined by scale_ratio
scale_ratio=0.2


# Step1: data format convert (optional)
echo "Step1: data format convert"
python $PROJ_DIR/perspective/2_finetune/data_format_convert.py \
    --input_dir $PROJ_DIR/data/${Dataset} \
    --output_dir $PROJ_DIR/datasets/${Dataset} \
    --file_pattern "processed_data_*.csv"

echo "Step1 finished."

# Step2: embedding generation
echo "Step2: embedding generation"
for dataset in ${Dataset} #jiangxi_0311_unlabel # banking77 clinc mtop_intent massive_intent few_rel_nat few_nerd_nat few_event
do
    for scale in large
    do
        CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        python $PROJ_DIR/perspective/2_finetune/get_embedding_e5.py \
            --model-name-or-path ${embedding_model_path} \
            --input_path $PROJ_DIR/datasets/${dataset}/${scale}.jsonl \
            --output_path $PROJ_DIR/datasets/${dataset}/${scale}_embeds_${enbedding_model_name}.hdf5 \
            --scale $scale 
            # --measure
    done
done

# Step3 : cluster
# Step 3.1 cluster to remove noise data, and generate sampled pairs
echo "Step3 : cluster"
echo "Step3.1 cluster with hdbscan to remove noise data, and generate sampled pairs, then cluster with agglo"
# 得到基于hdbscan的聚类结果
for dataset in ${Dataset} #banking77
do
    for k in ${k}
    do
        python $PROJ_DIR/granularity/hdbscan_agglo.py \
            --dataset $dataset \
            --data_path ./datasets/${dataset}/${scale}.jsonl \
            --feat_path ./datasets/${dataset}/${scale}_embeds_${model_name}.hdf5 \
            --scale $scale \
            --embed_method $embed_method \
            --k $k \
            --output_dir sampled_pair_results_${cluster_method} \
            --cluster_method $cluster_method \
            --min_clusters ${min_clusters} \
            --max_clusters ${max_clusters} \
            --scale_ratio ${scale_ratio}
            --seed 100
    done
done
echo "Step3.1 finished."

# Step3.2 predict pairs by LLM

# Step3.2.1 start vllm server
echo "Step3.2.1 start vllm server"
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
nohup \
python -m vllm.entrypoints.openai.api_server \
    --port 8009 \
    --served-model-name ${judge_model_name} \
    --model ${judge_model_path} \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 32768 \
    --max-num-batched-tokens 40960 \
    --max-num-seqs 64 \
    --disable-log-requests \
    --enable-prefix-caching \
>> vllm_server_${judge_model_name}.log 2>&1 &

# Waiting for vLLM server to start
while ! curl -s http://0.0.0.0:8009/health > /dev/null; do
    echo "Waiting for vLLM server(${judge_model_name}) to start ..."
    sleep 5
done
echo "vLLM server(${judge_model_name}) is ready! Server URL: http://0.0.0.0:8009"


# Step3.2.2 predict pairs by LLM
echo "Step3.2.2 predict pairs by LLM"
for dataset in ${Dataset} #jiangxi_0311 #banking77
do
    link_path=sampled_pair_results_${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100.json
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python $PROJ_DIR/granularity/predict_pairs.py \
        --dataset $dataset \
        --data_path $link_path \
        --model_name $judge_model_name \
        --model_org $MODEL_ORG \
        --prompt_file $PROJ_DIR/granularity/prompts_pair_exps_pair_v3.json \
        --temperature 0 \
        --toml_file_path  $TOML_FILE_PATH \
        --output_dir predicted_pair_results_${cluster_method}
        # --debug
done

# pkill -f "vllm.entrypoints.openai.api_server"
# echo "vLLM server stopped."  

echo "Step3.2.2 finished."

# Step3.3 find num clusters with highest score
echo "Step3.3 find num clusters with highest score"
for dataset in ${Dataset} #banking77
do
    for embed in unfinetuned
    do
        for k in ${k}
        do
            python $PROJ_DIR/granularity/predict_num_clusters.py \
                --dataset $dataset \
                --embed_method $embed \
                --scale ${scale} \
                --cluster_method ${cluster_method} \
                --data_path ../datasets/$dataset/large_filter.jsonl \
                --clustering_results sampled_pair_results_${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100.json \
                --pred_path predicted_pair_results_${cluster_method}/${dataset}_embed=unfinetuned_s=large_k=${k}_multigran200-400_seed=100-${judge_model_name}-prompts_pair_exps_pair_v3.json \
                --output_dir ../datasets/$dataset/ \
                --min_clusters ${min_clusters} \
                --max_clusters ${max_clusters}
        done
    done
done
echo "Step3.3 finished."


