import os
import json
import argparse
import glob
import tqdm
import pandas as pd

def main(input_dir, file_pattern, output_file):
    # get the files which match the pattern
    input_files = glob.glob(os.path.join(input_dir, file_pattern))

    # convert each json file to jsonl format
    jsonl_writer = open(output_file, 'w', encoding='utf-8')
    # add tqdm
    for input_file in tqdm.tqdm(input_files, desc=f"Converting files", total=len(input_files)):
        # read data from sheet0 in a xlxs file, skip the first row
        df = pd.read_excel(input_file, sheet_name='Sheet1', header=0, index_col=None)
        print(df.head())
        for index, row in df.iterrows():
            input = row['input']
            unique_id = row['idx']
            cluster_id = row['cluster_id']
            line = {
                "task": "social_event",
                "raw_cluster_id": cluster_id,
                "input": input,
                "unique_id": unique_id,
            }
            jsonl_writer.write(json.dumps(line, ensure_ascii=False) + '\n')
        
        # ---------- data1
        # with open(input_file, 'r', encoding='utf-8') as f:
        #     data = json.load(f)
        #     for item in data:
        #         input = item.get('content_text', '')
        #         # input_ori = item.get('content_text_ori', '')
        #         unique_id = item.get('unique_id', '')
        #         line = {
        #             "task": "social_event",
        #             "input": input,
        #             # "input_ori": input_ori,
        #             "unique_id": unique_id,
        #         }
        #         jsonl_writer.write(json.dumps(line, ensure_ascii=False) + '\n')

        print(f"Converted {input_file} to {output_file}.")

    jsonl_writer.close()
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--file_pattern', type=str, default="processed_data_*.csv")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, "large.jsonl")

    main(
        input_dir=args.input_dir,
        file_pattern=args.file_pattern,
        output_file=output_file,
    )