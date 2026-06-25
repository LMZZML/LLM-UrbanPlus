import os
import argparse
from pathlib import Path

import torch
import json
from collections import defaultdict
from safetensors import safe_open

def parse_args():
    parser = argparse.ArgumentParser(description='Extract EmbeddingProjector weights')
    parser.add_argument('--model_name_or_path', type=str, help='model folder')
    parser.add_argument('--output', type=str, help='output file')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    keys_to_match = ['embedding_projector', 'embed_tokens', 'embed_in']
    ckpt_to_key = defaultdict(list)
    try:
        model_indices = json.load(open(os.path.join(args.model_name_or_path, 'model.safetensors.index.json')))
        for k, v in model_indices['weight_map'].items():
            if any(key_match in k for key_match in keys_to_match):
                ckpt_to_key[v].append(k)
    except FileNotFoundError:
        # Smaller models or model checkpoints saved by DeepSpeed.
        v = 'model.safetensors'
        for k in torch.load(os.path.join(args.model_name_or_path, v), map_location='cpu').keys():
            if any(key_match in k for key_match in keys_to_match):
                ckpt_to_key[v].append(k)

    loaded_weights = {}

    for ckpt_name, weight_keys in ckpt_to_key.items():
        with safe_open(os.path.join(args.model_name_or_path, ckpt_name), framework="pt", device="cpu") as f:
            for k in weight_keys:
                loaded_weights[k] = f.get_tensor(k)

    print(loaded_weights.keys())

    Path(os.path.dirname(args.output)).mkdir(parents=True, exist_ok=True)
    torch.save(loaded_weights, args.output)
