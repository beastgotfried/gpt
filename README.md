# Transformers with BLMs
 
A GPT built from scratch exploring Bigram Language Models and Transformer architecture. Built along Andrej Karpathy's "Let's build GPT" tutorial.
 
![Architecture](https://raw.githubusercontent.com/beastgotfried/gpt/main/public/images/architecture_final.png)
 
---
 
## What this is
 
A character-level language model that implements a transformer from the ground up. Covers everything from raw text ingestion to a working GPT — bigram language model, self attention, multi headed neurons, cross entropy loss, and AdamW optimization.
 
---
 
## Stack
 
- Python
- PyTorch
---
 
## Quickstart
 
```bash
git clone https://github.com/beastgotfried/gpt
cd gpt
pip install torch
python train.py
```
 
---
 
## How it works
 
The model pipeline in order:
 
1. **Data** — load dataset, deduplicate characters, encode via `stoi`/`itos`, split 90-10 train-val
2. **Loss Evaluator** — calculates mean loss over x iterations across train and val sets
3. **Multi Headed Neurons** — creates key, query, value pairs with dropout and softmax weighted attention
4. **Feed Forward** — ReLU activation with dropout
5. **Bigram Language Model** — token + positional embeddings combined to predict next token via maximum likelihood
6. **Optimization** — AdamW optimizer with cross entropy loss
---
 
## Documentation
 
For a full breakdown of the architecture, the maths behind self attention, and implementation decisions refer to the **[full documentation here](your-site-url)**.
 
---
 
## Feedback
 
Spot an error or have questions? Reach out on Discord or Twitter.
