# ===== original embedding =====
# model_path="/mnt/workspace/pretrain_model/multilingual-e5-large-instruct"
# model_path="/mnt/workspace/pretrain_model/qwen2/qwen/gte-Qwen2-7B-instruct"
# model_path="/mnt/workspace/pretrain_model/Linq-AI-Research/Linq-Embed-Mistral"
model_path="/mnt/workspace/pretrain_model/BAAI/bge-large-zh-v1.5"

# get the model_name form model_path
model_name=$(basename $model_path)

for dataset in jiangxi_0311_unlabel # banking77 clinc mtop_intent massive_intent few_rel_nat few_nerd_nat few_event
do
    for scale in large
    do
        CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python get_embedding_e5.py \
            --model-name-or-path ${model_path} \
            --input_path ../../datasets/${dataset}/${scale}.jsonl \
            --output_path ../../datasets/${dataset}/${scale}_embeds_${model_name}.hdf5 \
            --scale $scale 
            # --measure
    done
done


# # ===== with checkpoint =====
# dataset=banking77
# scale=small
# checkpoint_path="/mnt/workspace/huanglvjun/ClusterLLM/perspective/2_finetune/checkpoints/finetune-pretrain-1024-gpt-noprior/instructor-large-banking77-d=67.0-epoch=15"
# CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python get_embedding_e5.py \
#     --model-name-or-path $model_name \
#     --checkpoint $checkpoint_path \
#     --input_path ../../datasets/${dataset}/${scale}.jsonl \
#     --output_path ${checkpoint_path}/${scale}_embeds_e5.hdf5 \
#     --scale $scale \
#     --measure