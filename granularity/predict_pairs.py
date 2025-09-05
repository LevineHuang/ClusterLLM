# the model takes in a pair of  datapoints
import os
import json
import argparse
from openai import OpenAI
from tqdm import tqdm
from tools import delayed_completion, load_api_key

def prepare_data(prompt, datum):
    postfix = "\n\nPlease respond with 'Yes' or 'No' without explanation."
    input_txt = datum["input"]
    return prompt + input_txt + postfix

def post_process(completion):
    content = completion.choices[0].message.content.strip()
    result = []
    if 'Yes' in content and 'No' not in content:
        result.append('Yes')
    elif 'No' in content and 'Yes' not in content:
        result.append('No')
    return content, result

def predict(args):
    load_api_key(toml_file_path=args.toml_file_path)
    match args.model_org:
        case "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("OPENAI_BASE_URL")
        case "vllm":
            api_key = 'Empty'
            base_url = os.getenv("VLLM_API_BASE")
        case _ :
            raise ValueError("Invalid model name")

    client = OpenAI(api_key=api_key, base_url=base_url)

    prompt_file_name = args.prompt_file.split("/")[-1].split(".")[0]

    pred_path = args.data_path.split("/")[-1].replace(".json", f"-{args.model_name}-{prompt_file_name}.json")
    os.makedirs(args.output_dir, exist_ok=True)
    pred_path = os.path.join(args.output_dir, pred_path)
    print("Save in: ", pred_path)
    
    num_clusters = None
    if os.path.exists(pred_path):
        with open(pred_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                if 'num_clusters' in data:
                    num_clusters = data['num_clusters']
                data = data['test_inputs']
    else:
        with open(args.data_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                if 'num_clusters' in data:
                    num_clusters = data['num_clusters']
                data = data['test_inputs']
    
    if args.previous_path is not None:
        with open(args.previous_path, 'r') as f:
            prev_data = json.load(f)
            if isinstance(prev_data, dict):
                prev_data = prev_data['test_inputs']
        prev_inputs = {d['input']: d for d in prev_data}
    else:
        prev_inputs = {}
    
    with open(args.prompt_file, 'r') as f:
        prompts = json.load(f)
        task_prompt = prompts[args.dataset]
    
    for d in data:
        if 'prepared' not in d:
            d['prepared'] = prepare_data(task_prompt, d)
    
    for idx, datum in tqdm(enumerate(data), total=len(data)):
        if idx == 0:
            print(datum['prepared'])
        # breakpoint()
        if 'prediction' in datum:
            continue
        if datum['input'] in prev_inputs:
            data[idx]['content'] = prev_inputs[datum['input']]['content']
            data[idx]['prediction'] = prev_inputs[datum['input']]['prediction']
            continue
        messages = [
            {"role": "user", "content": datum['prepared']}
        ]
        
        # completion, error = delayed_completion(delay_in_seconds=args.delay, max_trials=args.max_trials, model=args.model_name, messages=messages, max_tokens=10, temperature=args.temperature)
        completion, error = delayed_completion(client, delay_in_seconds=args.delay, max_trials=args.max_trials, model=args.model_name, messages=messages, max_tokens=10, temperature=args.temperature)

        if completion is None:
            print(f"Saving data after {idx + 1} inference.")
            with open(pred_path, 'w', encoding="utf-8") as f:
                if num_clusters is not None:
                    data = {"num_clusters": num_clusters, "test_inputs": data}
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(error)
            breakpoint()
        else:
            content, results = post_process(completion)
            data[idx]['content'] = content
            data[idx]['prediction'] =  results
            # breakpoint()
        
        if idx % args.save_every == 0 and idx > 0:
            print(f"Saving data after {idx + 1} inference.")
            with open(pred_path, "w", encoding="utf-8") as f:
                if num_clusters is not None:
                    data = {"num_clusters": num_clusters, "test_inputs": data}
                json.dump(data, f, ensure_ascii=False, indent=4)
            if isinstance(data, dict):
                data = data['test_inputs']
        
        if idx > 10 and args.debug:
            break
    
    with open(pred_path, "w", encoding="utf-8") as f:
        if num_clusters is not None:
            data = {"num_clusters": num_clusters, "test_inputs": data}
        json.dump(data, f, ensure_ascii=False, indent=4)
    print("Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None, type=str)
    parser.add_argument("--data_path", default=None, type=str)
    parser.add_argument("--model_org", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="gpt-4")
    parser.add_argument("--toml_file_path", type=str, required=True)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--max_trials", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_responses", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--previous_path", type=str, default=None)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="predicted_pair_results")
    parser.add_argument("--debug", action="store_true", help="whether in debug mode")
    args = parser.parse_args()

    predict(args)
    