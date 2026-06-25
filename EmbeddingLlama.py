import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from transformers import LlamaPreTrainedModel, LlamaModel, Cache
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast
from transformers.utils import replace_return_docstrings, add_start_docstrings_to_model_forward

DEFAULT_EMBEDDING_TOKEN = "<area>"
DEFAULT_EMBEDDING_PATCH_TOKEN = "<area_patch>"
DEFAULT_EMBEDDING_START_TOKEN = "<area_start>"
DEFAULT_EMBEDDING_END_TOKEN = "<area_end>"


class tokenConfig:
    def __init__(self):
        self.embedding_start_token = None
        self.embedding_end_token = None
        self.embedding_patch_token = None


class UserEmbedding:
    def __init__(self, embedding_path=None):
        self.embeddings = torch.load(embedding_path)
        self.config = tokenConfig()

    def get(self, uid_list):
        uid_tensor = torch.tensor(uid_list, dtype=torch.long, device=self.embeddings.device)
        embeddings = self.embeddings.index_select(0, uid_tensor)
        return embeddings

    def to(self, dtype, device=None):
        self.embeddings = self.embeddings.to(dtype=dtype)

def gradient_hook(grad):
    print(f"Gradient is being computed: {grad is not None}")

class EmbeddingLlamaModel(LlamaModel):

    def __init__(self, config, model_config=None):
        super(EmbeddingLlamaModel, self).__init__(config)

        self.embedding_module = UserEmbedding(model_config["embedding_path"])

        self.embedding_projector = nn.Linear(model_config["embedding_hidden_size"], config.hidden_size)
        # self.embedding_projector.weight.register_hook(gradient_hook)

    def get_embedding_module(self):
        embedding_module = getattr(self, 'embedding_module', None)
        if type(embedding_module) is list:
            embedding_module = embedding_module[0]
        return embedding_module

    def initialize_embedding_modules(self, pretrain_embedding_mlp_adapter=None):
        if pretrain_embedding_mlp_adapter is not None:
            embedding_projector_weights = torch.load(pretrain_embedding_mlp_adapter, map_location='cpu')
            self.embedding_projector.load_state_dict(
                {k.split('.')[-1]: v for k, v in embedding_projector_weights.items() if 'embedding_projector' in k})

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            users: Optional[List] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # HACK: replace back original embeddings for LLaVA pretraining
        orig_embeds_params = getattr(self, 'orig_embeds_params', None)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        embedding_module = self.get_embedding_module()
        if embedding_module is not None and input_ids.shape[1] != 1 and users is not None:

            if type(users) is list:
                user_embedding_features = []
                for user_list in users:
                    user_embeddings = embedding_module.get(user_list).to(dtype=inputs_embeds.dtype,
                                                                     device=self.embedding_projector.weight.device)
                    user_embedding_features.append(self.embedding_projector(user_embeddings))
            else:
                raise ValueError(f'user_embedding is expected to be a list but got {type(users)}')

            dummy_user_embeddings = torch.zeros(256, 256, device=self.embedding_projector.weight.device,
                                                dtype=inputs_embeds.dtype)
            dummy_user_embeddings = self.embedding_projector(dummy_user_embeddings)

            new_input_embeds = []
            # cur_user_idx = 0
            for idx, (cur_input_ids, cur_input_embeds) in enumerate(zip(input_ids, inputs_embeds)):
                if (cur_input_ids == embedding_module.config.embedding_patch_token).sum() == 0:
                    # multimodal LLM, but the current sample is not multimodal
                    cur_input_embeds = cur_input_embeds + (0. * dummy_user_embeddings).sum()
                    new_input_embeds.append(cur_input_embeds)
                    continue
                if (cur_input_ids == embedding_module.config.embedding_start_token).sum() != (
                        cur_input_ids == embedding_module.config.embedding_end_token).sum():
                    raise ValueError(
                        "The number of embedding start tokens and embedding end tokens should be the same.")
                embedding_start_tokens = \
                    torch.where(cur_input_ids == embedding_module.config.embedding_start_token)[0]
                # print(graph_start_tokens)
                for embedding_start_token_pos in embedding_start_tokens:
                    cur_user_features = user_embedding_features[idx].to(device=cur_input_embeds.device)
                    num_patches = cur_user_features.shape[0]
                    if not torch.eq(cur_input_ids[
                        embedding_start_token_pos + num_patches + 1], embedding_module.config.embedding_end_token):
                        raise ValueError("The embedding end token should follow the embedding start token.")
                    if orig_embeds_params is not None:
                        cur_new_input_embeds = torch.cat((cur_input_embeds[:embedding_start_token_pos].detach(),
                                                          cur_input_embeds[
                                                          embedding_start_token_pos:embedding_start_token_pos + 1],
                                                          cur_user_features, cur_input_embeds[
                                                                             embedding_start_token_pos + num_patches + 1:embedding_start_token_pos + num_patches + 2],
                                                          cur_input_embeds[
                                                          embedding_start_token_pos + num_patches + 2:].detach()),
                                                         dim=0)
                    else:
                        cur_new_input_embeds = torch.cat((cur_input_embeds[:embedding_start_token_pos + 1],
                                                          cur_user_features, cur_input_embeds[
                                                                             embedding_start_token_pos + num_patches + 1:]),
                                                         dim=0)
                new_input_embeds.append(cur_new_input_embeds)
            inputs_embeds = torch.stack(new_input_embeds, dim=0)

        return super(EmbeddingLlamaModel, self).forward(
            input_ids=None, attention_mask=attention_mask, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )


class EmbeddingLlamaForCausalLM(LlamaPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config, model_config):
        super().__init__(config)
        self.model = EmbeddingLlamaModel(config, model_config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def get_model(self):
        return self.model

    def get_embedding_module(self):
        return self.get_model().get_embedding_module()

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            users: Optional[List] = None,
            cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            # position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            users=users,
            return_dict=return_dict,
            # cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
            self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, cache_position=None,
            **kwargs
    ):
        # With static cache, the `past_key_values` is None
        has_static_cache = False
        if past_key_values is None:
            past_key_values = getattr(getattr(self.model.layers[0], "self_attn", {}), "past_key_value", None)
            has_static_cache = past_key_values is not None

        past_length = 0
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                past_length = cache_position[0] if cache_position is not None else past_key_values.get_seq_length()
                max_cache_length = (
                    torch.tensor(past_key_values.get_max_length(), device=input_ids.device)
                    if past_key_values.get_max_length() is not None
                    else None
                )
                cache_length = past_length if max_cache_length is None else torch.min(max_cache_length, past_length)
            # TODO joao: remove this `else` after `generate` prioritizes `Cache` objects
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusively passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                    max_cache_length is not None
                    and attention_mask is not None
                    and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            # The `contiguous()` here is necessary to have a static stride during decoding. torchdynamo otherwise
            # recompiles graphs as the stride of the inputs is a guard. Ref: https://github.com/huggingface/transformers/pull/29114
            # TODO: use `next_tokens` directly instead.
            model_inputs = {"input_ids": input_ids.contiguous()}

        input_length = position_ids.shape[-1] if position_ids is not None else input_ids.shape[-1]
        if cache_position is None:
            cache_position = torch.arange(past_length, past_length + input_length, device=input_ids.device)
        else:
            cache_position = cache_position[-input_length:]

        if has_static_cache:
            past_key_values = None

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "users": [kwargs.get("users", None)]
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past

    def initialize_embedding_tokenizer(self, tokenizer,
                                       tune_embedding_mlp_adapter=False, pretrain_embedding_mlp_adapter=None):
        embedding_module_config = self.get_embedding_module().config

        # image patch
        tokenizer.add_tokens([DEFAULT_EMBEDDING_PATCH_TOKEN], special_tokens=True)

        self.resize_token_embeddings(len(tokenizer))

        num_new_tokens = tokenizer.add_tokens([DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN],
                                              special_tokens=True)
        self.resize_token_embeddings(len(tokenizer))
        embedding_module_config.embedding_start_token, embedding_module_config.embedding_end_token = tokenizer.convert_tokens_to_ids(
            [DEFAULT_EMBEDDING_START_TOKEN, DEFAULT_EMBEDDING_END_TOKEN])

        if num_new_tokens > 0:
            input_embeddings = self.get_input_embeddings().weight.data
            output_embeddings = self.get_output_embeddings().weight.data

            input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
                dim=0, keepdim=True)
            output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
                dim=0, keepdim=True)

            input_embeddings[-num_new_tokens:] = input_embeddings_avg
            output_embeddings[-num_new_tokens:] = output_embeddings_avg

 
        if tune_embedding_mlp_adapter:
            self.get_model().orig_embeds_params = [
                self.get_input_embeddings().weight.data.clone()]
            for p in self.get_input_embeddings().parameters():
                p.requires_grad = True
            for p in self.get_output_embeddings().parameters():
                p.requires_grad = False


        if pretrain_embedding_mlp_adapter:
            embedding_projector_weights = torch.load(pretrain_embedding_mlp_adapter, map_location='cpu')
            embed_tokens_weight = embedding_projector_weights['model.embed_tokens.weight']
            assert num_new_tokens == 2
            if input_embeddings.shape == embed_tokens_weight.shape:
                input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
            elif embed_tokens_weight.shape[0] == num_new_tokens:
                input_embeddings[-num_new_tokens:] = embed_tokens_weight
            else:
                raise ValueError(
                    f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")

        embedding_module_config.embedding_patch_token = \
            tokenizer.convert_tokens_to_ids([DEFAULT_EMBEDDING_PATCH_TOKEN])[0]
