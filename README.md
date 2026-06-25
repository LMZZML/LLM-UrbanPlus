# LLM-UrbanPlus

LLM-UrbanPlus is an urban-enhanced large language model framework designed to incorporate region embeddings into LLM-based urban sensing and understanding tasks. The framework extends Llama3-8B-Instruct with an embedding projector, enabling the model to understand external area-level representations and perform downstream urban prediction and reasoning tasks through natural language instructions.

## Overview

This repository provides the core implementation of LLM-UrbanPlus, including:

* Fine-tuning Llama3-8B-Instruct with external area embeddings.
* Training an embedding projector while optionally freezing the LLM backbone.
* Extracting the trained embedding projector for subsequent training or deployment.
* Evaluating the model on multiple downstream urban tasks.

The current implementation uses area embeddings stored in `area_embedding.pt` and instruction-style training data stored in `data/instructions.json`.

## Environment

The code is implemented in Python and built upon PyTorch, Hugging Face Transformers, PEFT, and Safetensors. The model backbone requires **Llama3-8B-Instruct**.

A typical environment includes:

```bash
python >= 3.10
torch
transformers
peft
safetensors
accelerate
tqdm
numpy
pandas
```

The code can run on computing hardware **BI-V150**. When running on BI-V150 or other GPU/NPU environments, please ensure that the corresponding PyTorch runtime, device driver, and acceleration toolkit are correctly configured.

## Repository Structure

```text
LLM-UrbanPlus/
├── data/
│   ├── instructions.json              # Instruction tuning data
│   └── downstream/                    # Downstream task evaluation data
├── area_embedding.pt                  # Pre-computed area embeddings
├── EmbeddingLlama.py                  # Llama model extended with area embedding modules
├── conversation.py                    # Conversation templates
├── downstreamTrainer.py               # Customized trainer for saving projector-related weights
├── fine_tune.py                       # Fine-tuning script
├── extract_embedding_projector.py     # Script for extracting embedding projector weights
├── evaluation.py                      # Downstream evaluation script
└── README.md
```

## Preparation

Before training, please prepare the following files:

1. **Base model**

   Download or prepare the local path of `Llama3-8B-Instruct`.

   In `fine_tune.py`, set:

   ```python
   model_name_or_path = "path/to/Llama3-8B-Instruct"
   ```

2. **Instruction data**

   The default instruction data path is:

   ```text
   ./data/instructions.json
   ```

   Each sample should follow the conversation-style format used by the training script and may include a `users` field for indexing the corresponding area embeddings.

3. **Area embeddings**

   The default embedding path is:

   ```text
   ./area_embedding.pt
   ```

   The embeddings are loaded by the embedding module and projected into the hidden space of the language model through the embedding projector.

## Fine-tuning

To fine-tune the embedding projector while freezing the LLM backbone, run:

```bash
python fine_tune.py \
  --freeze_backbone \
  --tune_embedding_mlp_adapter \
  --data_path "./data/instructions.json" \
  --embedding_path "./area_embedding.pt" \
  --model_output_dir "./output/saved_model" \
  --check_point_output_dir "./output/check_point" \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 1 \
  --save_steps 100 \
  --stage 1
```

The output model will be saved to:

```text
./output/saved_model_stage_1
```

The checkpoint directory will be automatically created under:

```text
./output/check_point_stage_1_*
```

During this stage, the LLM backbone can be frozen while the embedding projector and related embedding tokens are trained, allowing the model to align area-level representations with the language model space.

## Extract Embedding Projector

After stage-1 fine-tuning, the trained embedding projector can be extracted by running:

```bash
python extract_embedding_projector.py \
  --model_name_or_path "./output/saved_model_stage_1" \
  --output "./output/saved_model_stage_1_projector/stage_1_projector.bin"
```

The extracted projector weights can be used for subsequent training, analysis, or deployment.

## Evaluation

To evaluate the fine-tuned model on downstream urban tasks, run:

```bash
python evaluation.py \
  --base_model_path "./output/saved_model_stage_1" \
  --embedding_path "./area_embedding.pt"
```

By default, the evaluation script processes the following downstream tasks:

```text
house_price_median
shop
crash
crime
tree
```

Evaluation results will be saved under:

```text
results/V1/
```

For each task, the script outputs sample-level prediction results and an evaluation report containing overall accuracy, category-level statistics, and predicted category distributions.

## Notes

* `Llama3-8B-Instruct` is required as the base model.
* The default maximum sequence length is set to 4096.
* The model uses `bfloat16` loading by default.
* The area embedding hidden size is set to 256 in the current implementation.
* Please make sure that the index values in the `users` field are consistent with the rows of `area_embedding.pt`.
* If you modify the location or dimension of area embeddings, update the corresponding arguments or model configuration accordingly.


If you find this repository useful, please cite the related paper or project once available.
