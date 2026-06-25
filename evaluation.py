import argparse
import copy
import json
import os
import random
from collections import defaultdict
import numpy as np
import torch
from conversation import conv_templates, SeparatorStyle
from model.EmbeddingLlama import EmbeddingLlamaForCausalLM, DEFAULT_EMBEDDING_PATCH_TOKEN, \
    DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN, DEFAULT_EMBEDDING_TOKEN
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, set_seed, GenerationConfig


random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)
torch.cuda.manual_seed_all(random_seed)
set_seed(random_seed)

version = "V1"
data_dir = "data/downstream"
results_dir = f'results/{version}'
os.makedirs(results_dir, exist_ok=True)


class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = [tokenizer(keyword).input_ids for keyword in keywords]
        self.keyword_ids = [keyword_id[0] for keyword_id in self.keyword_ids if
                            type(keyword_id) is list and len(keyword_id) == 1]
        self.tokenizer = tokenizer
        self.start_len = None
        self.input_ids = input_ids

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if self.start_len is None:
            self.start_len = self.input_ids.shape[1]
        else:
            for keyword_id in self.keyword_ids:
                if output_ids[0, -1] == keyword_id:
                    return True
            outputs = self.tokenizer.batch_decode(output_ids[:, self.start_len:], skip_special_tokens=True)[0]
            for keyword in self.keywords:
                if keyword in outputs:
                    return True
        return False


def load_prompting_file(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    import torch

    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)


@torch.inference_mode()
def eval_model(args):
    # Model
    disable_torch_init()
    # model_name = os.path.expanduser(args.model_name)
    print('start loading')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    print('finish loading')

    # TODO: add graph tower
    model_config = dict(embedding_path=args.embedding_path,
                        embedding_hidden_size=256)

    print('start loading')

    model = EmbeddingLlamaForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.bfloat16, use_cache=True,
                                                      device_map="auto", model_config=model_config)
    model.generation_config = GenerationConfig.from_pretrained(args.base_model_path, output_hidden_states=True,
                                                                    return_dict_in_generate=True)
    # model = PeftModel.from_pretrained(model, model_id=args.peft_model_path)
    print('finish loading')

    num_new_tokens = tokenizer.add_tokens([DEFAULT_EMBEDDING_PATCH_TOKEN], special_tokens=True)
    assert num_new_tokens == 0, "the token, DEFAULT_EMBEDDING_PATCH_TOKEN, hasn't been added to vocabulary !"
    num_new_tokens = tokenizer.add_tokens([DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN],
                                          special_tokens=True)
    assert num_new_tokens == 0, "the tokens, DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN, haven't been added to vocabulary !"

    embedding_config = model.get_embedding_module().config
    embedding_config.embedding_patch_token = tokenizer.convert_tokens_to_ids([DEFAULT_EMBEDDING_PATCH_TOKEN])[0]
    embedding_config.embedding_start_token, embedding_config.embedding_end_token = tokenizer.convert_tokens_to_ids(
        [DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN])

    # task_list = ["description"]
    task_list = ["house_price_median", "shop", "crash", "crime", "tree"]  # Task List
    for my_task in task_list:
        print(f"Processing task: {my_task}")
        # load prompting file
        prompt_file = load_prompting_file(f"{data_dir}/prompt_{my_task}_data.json")
        res_data = []

        correct = 0
        total = 0
        category_counts = defaultdict(int)
        category_corrects = defaultdict(int)
        predicted_category_counts = defaultdict(int)
        cur = 1
        all_last_hidden_states = []
        all_pooled_vectors = []
        for idx, instruct_item in tqdm(enumerate(prompt_file), total=len(prompt_file), desc="Testing"):

            embedding_token_len = len(instruct_item['users'])

            qs = instruct_item["conversations"][0]["value"]

            replace_token = DEFAULT_EMBEDDING_PATCH_TOKEN * embedding_token_len
            replace_token = DEFAULT_EMBEDDING_START_TOKEN + replace_token + DEFAULT_EMBEDDING_END_TOKEN
            qs = qs.replace(DEFAULT_EMBEDDING_TOKEN, replace_token)

            conv_mode = "conv_ourChat_inference"

            if args.conv_mode is not None and conv_mode != args.conv_mode:
                print('[WARNING] the auto inferred conversation mode is {}, while `--conv-mode` is {}, using {}'.format(
                    conv_mode, args.conv_mode, args.conv_mode))
            else:
                args.conv_mode = conv_mode

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            
            prompt = conv.get_prompt()
            inputs = tokenizer([prompt])

            input_ids = torch.as_tensor(inputs.input_ids).cuda()

            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids,
                    users=instruct_item['users'],
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.01,
                    repetition_penalty=1.1,
                    max_new_tokens=512,
                    eos_token_id=tokenizer.encode('<|eot_id|>')[0],
                )
            ############################### Get hidden states ################################
            output_ids = outputs.sequences
            last_hidden_states = outputs.hidden_states[-1]
            last_hidden_states = [state.to(torch.float32) for state in last_hidden_states]
            stacked_states = torch.stack(last_hidden_states, dim=0)

            # (seqLen, hidden_size)
            avg_pooled_state = torch.mean(stacked_states, dim=0).squeeze()
            all_pooled_vectors.append(avg_pooled_state.cpu().numpy())
            ###################################################################################

            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            outputs = outputs.strip()

            start_index = outputs.find("{")
            end_index = outputs.find("}") + 1
            if start_index != -1 and end_index != -1:
                json_response = outputs[start_index:end_index]
                try:
                    response_json = json.loads(json_response)
                    response_category = str(response_json.get("target", ""))
                except json.JSONDecodeError:
                    response_category = f'{instruct_item["users"][0]} Error!'
            else:
                response_category = f'{instruct_item["users"][0]} Error!'
            target = str(instruct_item["conversations"][1]["value"])
            # Get Ans
            if response_category == target:
                correct += 1
                category_corrects[target] += 1
            total += 1
            category_counts[target] += 1
            predicted_category_counts[response_category] += 1
            if my_task == "description":
                res_data.append({
                    "LocationID": instruct_item["users"][0],
                    "response": outputs,
                })
            else:
                res_data.append({
                    "LocationID": instruct_item["users"][0],
                    "predicted": response_category,
                    "label": target,
                    "response": outputs,
                })

        results_path = os.path.join(results_dir, f'sample_{my_task}_results.json')
        with open(results_path, 'w') as f:
            json.dump(res_data, f, indent=4)
        if my_task == "description":
            all_last_hidden_states_np = np.array(all_pooled_vectors)
            np.save('last_hidden_states.npy', all_last_hidden_states_np)
        else:
            accuracy = correct / total
            print(f"Overall Accuracy: {accuracy:.2f}")

            category_stats = {}
            for category in category_counts.keys():
                category_stats[category] = {
                    "total": category_counts[category],
                    "correct": category_corrects[category],
                    "accuracy": category_corrects[category] / category_counts[category]
                }
                print(
                    f"Category {category} - Total: {category_counts[category]}, Correct: {category_corrects[category]}, Accuracy: {category_stats[category]['accuracy']:.2f}")

            predicted_category_stats = {category: count for category, count in predicted_category_counts.items()}
            for category, count in predicted_category_stats.items():
                print(f"Predicted Category {category} - Count: {count}")

            evaluation_report = {
                "overall_accuracy": accuracy,
                "category_stats": category_stats,
                "predicted_category_stats": predicted_category_stats
            }

            report_path = os.path.join(results_dir, f'evaluation_{my_task}_report.json')
            with open(report_path, 'w') as f:
                json.dump(evaluation_report, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, default="./V3_output_0726/saved_model_stage_1")
    # parser.add_argument("--peft_model_path", type=str, default="../output/saved_model_stage_2")
    parser.add_argument("--embedding_path", type=str, default="./area_embedding.pt")
    parser.add_argument("--conv_mode", type=str, default="conv_ourChat_inference")
    args = parser.parse_args()
    eval_model(args)
