# clustering and sample pairs
bash scripts/sample_pairs.sh

# note: should add the prompt in the prompt_file
# start the LLM judge server using vllm.
bash scripts/predict_pairs.sh

# predict the number of clusters
bash scripts/predict_num_clusters.sh