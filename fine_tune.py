import argparse
import copy
import json
import os
from datetime import datetime

from torch.utils.data import Dataset

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from dataclasses import dataclass, field
from typing import Dict, Sequence, Optional

import transformers
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, GenerationConfig, LlamaForCausalLM
import torch
from peft import LoraConfig, TaskType, get_peft_model
import conversation as conversation_lib
from downstreamTrainer import DownStreamTrainer
from model.EmbeddingLlama import EmbeddingLlamaForCausalLM, DEFAULT_EMBEDDING_TOKEN, \
    DEFAULT_EMBEDDING_PATCH_TOKEN, DEFAULT_EMBEDDING_END_TOKEN, DEFAULT_EMBEDDING_START_TOKEN

model_name_or_path = ''

IGNORE_INDEX = -100


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "user":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "assistant":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


# TODO 
def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "user":
            target[cur_idx + 2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def preprocess_v1(
        sources,
        tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"user": conv.roles[0], "assistant": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from user
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())
    # Tokenize conversations
    input_ids = tokenizer(
        conversations,
        return_tensors="pt",
        padding="longest",
        max_length=tokenizer.model_max_length,
        truncation=True,
    ).input_ids
    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO
    sep = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum()) + 1

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep
            round_len = len(tokenizer(rou).input_ids)
            instruction_len = len(tokenizer(parts[0]).input_ids) - 1

            target[cur_len: cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess(
        sources: Sequence[str],
        tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask user words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.version == "v1":
        return preprocess_v1(sources, tokenizer)

    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    conversations_tokenized = _tokenize_fn(conversations, tokenizer)
    input_ids = conversations_tokenized["input_ids"]
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source],
                                      tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


def preprocess_multimodal(
        sources: Sequence[str],
        multimodal_cfg: dict,
        cur_token_len: int,
) -> Dict:
    is_multimodal = multimodal_cfg['is_multimodal']
    # image_token_len = multimodal_cfg['image_token_len']
    embedding_token_len = cur_token_len
    if not is_multimodal:
        return sources

    for source in sources:
        if multimodal_cfg['sep_embedding_conv_front']:
            assert DEFAULT_EMBEDDING_TOKEN in source[0]['value']
            source[0]['value'] = source[0]['value'].replace(DEFAULT_EMBEDDING_TOKEN, '').strip()
            source[0]['value'] = DEFAULT_EMBEDDING_TOKEN + conversation_lib.default_conversation.sep + \
                                 conversation_lib.default_conversation.roles[0] + ": " + source[0]['value']
        for sentence in source:
            replace_token = DEFAULT_EMBEDDING_PATCH_TOKEN * embedding_token_len
            replace_token = DEFAULT_EMBEDDING_START_TOKEN + replace_token + DEFAULT_EMBEDDING_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_EMBEDDING_TOKEN, replace_token)

    return sources


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer, multimodal_cfg: dict):
        super(LazySupervisedDataset, self).__init__()

        list_data_dict = json.load(open(data_path, "r"))

        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.multimodal_cfg = multimodal_cfg

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        # {'conversations': [{'from': 'user', 'value': "Given a sequence of user tokens {
        # <user_begin><user><user><user><user><user><user_end>} that indicates the user tokens from User 1 to User 5
        # in order, where each user token corresponds to one user's profile. Each token contains a description of the
        # user's profile, including information such as the user's age, preferences, whether or not they own a house,
        # whether or not they have children, whether or not they own a car. Here is a list of user profiles: {Profile
        # 1: a user with preferences: entertainment short video, who is 87 years old, owns a car: no, owns a house:
        # no, and has children: no; Profile 2: a user with preferences: entertainment short video, who is 70 years
        # old, owns a car: no, owns a house: no, and has children: yes; Profile 3: a user with preferences:
        # entertainment short video, who is 41 years old, owns a car: yes, owns a house: no, and has children: no;
        # Profile 4: a user with preferences: entertainment short video, who is 41 years old, owns a car: no,
        # owns a house: no, and has children: no; Profile 5: a user with preferences: entertainment short video,
        # who is 38 years old, owns a car: no, owns a house: no, and has children: no;}, please reorder the list of
        # papers according to the order of user tokens (i.e., complete the matching of user tokens and profiles)."},
        # {'from': 'assistant', 'value': 'Based on the given user tokens and the list of user profiles, we obtain the
        # matching of user tokens and profiles as follows: {User 1 corresponds to Profile 5, User 2 corresponds to
        # Profile 2, User 3 corresponds to Profile 3, User 4 corresponds to Profile 1, User 5 corresponds to Profile
        # 4}.'}], 'id': 0, 'users': [8, 9, 10, 11, 12]}
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"

        if 'users' in sources[0]:
            cur_token_len = len(sources[0]['users'])

            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]),
                self.multimodal_cfg, cur_token_len)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])
        data_dict = preprocess(
            sources,
            self.tokenizer)
        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0],
                             labels=data_dict["labels"][0])

        # image exist in the data
        if 'users' in self.list_data_dict[i]:
            data_dict['users'] = self.list_data_dict[i]['users']
        # elif self.multimodal_cfg['is_multimodal']:
        #     # image does not exist in the data, but the model is multimodal
        #     crop_size = self.multimodal_cfg['image_processor'].crop_size
        #     data_dict['image'] = torch.zeros(3, crop_size['height'], crop_size['width'])
        return data_dict


class SupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, tokenizer):
        super(SupervisedDataset, self).__init__()
        list_data_dict = json.load(open(data_path, "r"))

        sources = [example["conversations"] for example in list_data_dict]
        data_dict = preprocess(sources, tokenizer)

        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        if 'users' in instances[0]:
            batch['users'] = [instance['users'] for instance in instances]
            # images = [instance['image'] for instance in instances]
            # if all(x is not None and x.shape == images[0].shape for x in images):
            #     batch['images'] = torch.stack(images)
            # else:
            #     batch['images'] = images

        return batch


def make_supervised_data_module(tokenizer, lazy_preprocess=True, data_path=None, is_multimodal=True,
                                sep_embedding_conv_front=False) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    dataset_cls = (LazySupervisedDataset
                   if lazy_preprocess else SupervisedDataset)
    train_dataset = dataset_cls(tokenizer=tokenizer,
                                data_path=data_path,
                                multimodal_cfg=dict(
                                    is_multimodal=is_multimodal,
                                    sep_embedding_conv_front=sep_embedding_conv_front))
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names:  # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


@dataclass
class myTrainingArguments(transformers.TrainingArguments):
    tune_embedding_mlp_adapter: bool = field(default=False)


# DEFAULT_EOS_TOKEN = "</s>"
# DEFAULT_BOS_TOKEN = "<s>"
# DEFAULT_UNK_TOKEN = "<unk>"


def parse_args():
    parser = argparse.ArgumentParser(description='args for training')
    parser.add_argument('--freeze_backbone', action='store_true', help='whether to freeze the weight of llm')
    parser.add_argument('--lora_fine_tuning', action='store_true', help='whether to fine tune the llm by lora')
    parser.add_argument('--tune_embedding_mlp_adapter', action='store_true', help='whether to tune the embedding projector')
    parser.add_argument('--pretrain_embedding_mlp_adapter', type=str, help='the file path of pre-trained weight of '
                                                                           'embedding projector', default=None)
    parser.add_argument('--data_path', type=str, default='./data/instructions.json')
    parser.add_argument('--embedding_path', type=str, default='./area_embedding.pt')

    parser.add_argument('--sep_embedding_conv_front', action='store_true')
    parser.add_argument('--model_output_dir', type=str, default="./output/saved_model")
    parser.add_argument('--check_point_output_dir', type=str, default="./output/check_point")
    parser.add_argument('--per_device_train_batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--save_steps', type=int, default=500)

    parser.add_argument('--stage', type=int, default=1)
    args = parser.parse_args()
    return args


def train():
    args = parse_args()

    freeze_backbone = args.freeze_backbone
    lora_fine_tuning = args.lora_fine_tuning
    tune_embedding_mlp_adapter = args.tune_embedding_mlp_adapter
    pretrain_embedding_mlp_adapter = args.pretrain_embedding_mlp_adapter
    data_path = args.data_path
    embedding_path = args.embedding_path
    sep_embedding_conv_front = args.sep_embedding_conv_front
    model_output_dir = args.model_output_dir + f"_stage_{args.stage}"
    check_point_output_dir = args.check_point_output_dir + f"_stage_{args.stage}_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False,
                                              trust_remote_code=True, model_max_length=4096)

    # tokenizer.add_special_tokens({
    #     "eos_token": DEFAULT_EOS_TOKEN,
    #     "bos_token": DEFAULT_BOS_TOKEN,
    #     "unk_token": DEFAULT_UNK_TOKEN,
    # })
    tokenizer.pad_token = tokenizer.eos_token

    # tokenized_id = ds.map(process_func, remove_columns=ds.column_names)
    model_config = {}
    model_config.update(dict(embedding_path=embedding_path,
                             embedding_hidden_size=256))
    model = EmbeddingLlamaForCausalLM.from_pretrained(model_name_or_path, device_map="auto",
                                                      torch_dtype=torch.bfloat16,
                                                      model_config=model_config)

    model.get_model().initialize_embedding_modules(
        pretrain_embedding_mlp_adapter=args.pretrain_embedding_mlp_adapter
    )

    # model.get_model().embedding_projector.to(dtype=torch.bfloat16, device=device)
    # model.get_model().embedding_module.to(dtype=torch.bfloat16, device=device)
    model.get_model().embedding_projector.to(dtype=torch.bfloat16)
    model.get_model().embedding_module.to(dtype=torch.bfloat16)

    if freeze_backbone:
        model.get_model().requires_grad_(False)


    # for name, param in model.named_parameters():
    #     print(name, param.requires_grad)

    model.config.tune_embedding_mlp_adapter = tune_embedding_mlp_adapter

    if model.config.tune_embedding_mlp_adapter:
        model.requires_grad_(False)
        for p in model.get_model().embedding_projector.parameters():
            p.requires_grad = True


    model.config.pretrain_embedding_mlp_adapter = pretrain_embedding_mlp_adapter

    model.initialize_embedding_tokenizer(tokenizer,
                                         tune_embedding_mlp_adapter=model.config.tune_embedding_mlp_adapter,
                                         pretrain_embedding_mlp_adapter=model.config.pretrain_embedding_mlp_adapter)

 
    model.enable_input_require_grads()

    if lora_fine_tuning:
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=find_all_linear_names(model),
            # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            inference_mode=False,  
            r=8,  
            lora_alpha=32, 
            lora_dropout=0.1  
        )

        model = get_peft_model(model, config)

        model.print_trainable_parameters()

        print(model)

    print("-----------------------------------------------------------------")
    for name, param in model.named_parameters():
        print(name, param.requires_grad)

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_path=data_path,
                                              sep_embedding_conv_front=sep_embedding_conv_front)

    print('************************** parameters: #', sum(p.numel() for p in model.parameters() if p.requires_grad))

    args = myTrainingArguments(
        output_dir=check_point_output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=1,
        num_train_epochs=5,
        save_steps=args.save_steps,
        learning_rate=1e-4,
        save_on_each_node=True,
        gradient_checkpointing=True,
        tune_embedding_mlp_adapter=tune_embedding_mlp_adapter
    )

    trainer = DownStreamTrainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        **data_module)

    trainer.train()

    trainer.save_state()

    peft_model_id = model_output_dir

    trainer.model.save_pretrained(peft_model_id)

    tokenizer.save_pretrained(peft_model_id)


if __name__ == '__main__':
    train()
