# Fine-Tuning Llama 3.1 70B on DGX SPARK 
A Complete LoRA Workflow

## Introduction

Six months ago, fine-tuning a 70 billion parameter model required either deep pockets for cloud GPU clusters or access to university compute resources. Today, you can do it on your desk. The NVIDIA DGX Spark's 128GB of unified memory fundamentally changes what's possible for individual developers and small teams.

This article is your complete guide to fine-tuning Llama 3.1 70B using QLoRA on the DGX Spark. We'll cover three different framework approaches (Axolotl, Unsloth, and HuggingFace PEFT), explain the fundamental concepts from scratch, and run creative benchmark experiments that showcase what this hardware enables.

By the end, you'll understand:
- How LoRA and QLoRA work mathematically
- Why gradient checkpointing matters for memory
- How to calculate memory requirements
- Three complete workflows for fine-tuning
- Creative experiments to benchmark performance
- DGX Spark-specific optimizations

**Prerequisites:** Basic Python knowledge, familiarity with command line, and access to a DGX Spark (or similar high-memory system).

---

## Part 1: Fundamentals - Understanding the Magic

### What is LoRA (Low-Rank Adaptation)?

Traditional fine-tuning updates all parameters in a neural network. For a 70B parameter model, that means storing gradients, optimizer states, and activations for 70 billion parameters. The memory requirements are astronomical.

LoRA takes a different approach: instead of modifying the original weights, it adds small "adapter" matrices that learn the task-specific changes.

**The Mathematics:**

For any weight matrix W in the original model, LoRA keeps W frozen and adds a low-rank decomposition:

```
W' = W + BA
```

Where:
- W is the original weight matrix (frozen)
- B is a matrix of size (d × r)
- A is a matrix of size (r × k)
- r is the "rank" - typically 8, 16, 32, or 64

**Why this matters:** If W is 4096×4096, that's ~16M parameters. But if r=16:
- B is 4096×16 = 65,536 parameters
- A is 16×4096 = 65,536 parameters
- Total: 131,072 parameters (99.2% reduction!)

The **alpha parameter** scales the adapter contribution:
```
W' = W + (alpha/r) * BA
```

Higher alpha means stronger adaptation. Typical values: alpha = 2r (so alpha=32 for r=16).

**Memory savings:** Instead of storing gradients for 70B parameters, you only train ~100M parameters (the adapters). This is the key insight that makes desktop fine-tuning possible.

### What is QLoRA?

QLoRA extends LoRA with quantization. While LoRA reduces trainable parameters, the base model still needs to fit in memory. A 70B model in FP16 requires:

```
70B parameters × 2 bytes = 140GB
```

This exceeds even the DGX Spark's 128GB!

**QLoRA's solution:** Quantize the base model to 4 bits:

```
70B parameters × 0.5 bytes = 35GB
```

Now it fits comfortably, leaving ~90GB for activations, gradients, and optimizer states.

**How 4-bit quantization works:**

QLoRA uses NormalFloat 4-bit (NF4), which optimally represents normally-distributed weights:

1. Calculate blockwise statistics (mean, std)
2. Normalize weights to [-1, 1] range
3. Map to 16 discrete values optimized for normal distribution
4. Store only the 4-bit indices + block statistics

**Double quantization:** Even the block statistics get quantized to 8-bit, saving another ~0.37 bits per parameter.

**The catch:** During training, weights are dynamically dequantized to FP16/BF16 for computation, then quantized back. This adds ~10-15% compute overhead but makes training possible.

### Gradient Checkpointing

Even with LoRA and quantization, memory remains tight. Gradient checkpointing trades compute for memory.

**The problem:** During backpropagation, you need all forward pass activations. For a 70B model with 80 layers:

```
Activation memory ≈ batch_size × seq_length × hidden_dim × num_layers × 4 bytes
Activation memory ≈ 1 × 2048 × 8192 × 80 × 4 = ~5.2GB per sample
```

**The solution:** Don't store all activations. Only checkpoint every Nth layer. During backprop:
1. Recompute forward pass for missing activations
2. Calculate gradients
3. Discard activations again

**Trade-off:** ~30% slower training, but 3-4x less memory. On the DGX Spark, this is essential.

### Memory Mathematics: Can We Actually Do This?

Let's calculate memory requirements for fine-tuning Llama 3.1 70B with QLoRA:

**Model weights (4-bit quantized):**
```
70B × 0.5 bytes = 35GB
```

**LoRA adapters (FP16):**
Assuming r=16, adapting 40% of layers (typical for Q, K, V, O projections):
```
~100M trainable parameters × 2 bytes = 200MB
```

**Optimizer states (AdamW):**
Adam stores first and second moments for each trainable parameter:
```
100M × 2 states × 4 bytes = 800MB
```

**Gradients:**
```
100M × 2 bytes = 200MB
```

**Activations (with gradient checkpointing):**
```
~4GB per sample (checkpointing every 8 layers)
```

**Total per sample:**
```
35GB + 0.2GB + 0.8GB + 0.2GB + 4GB = ~40GB
```

**With micro-batch size of 1 and gradient accumulation:** We stay well under 128GB, leaving headroom for the OS and CUDA operations.

**Conclusion:** The DGX Spark's 128GB unified memory is sufficient, but you need all three techniques: QLoRA + gradient checkpointing + careful batch management.

---

## Part 2: The Domain - Long-Form Scientific Paper Analysis

For this tutorial, we're choosing a domain that specifically showcases the DGX Spark's advantages: **scientific paper analysis and summarization with full context**.

**Why this domain is perfect:**

1. **Long context windows:** Scientific papers are 8-20 pages. At ~500 tokens per page, that's 4K-10K tokens. The 128GB memory enables training with 8K-16K context windows that smaller systems can't handle.

2. **Complex reasoning:** Understanding scientific arguments requires tracking citations, methodologies, and results across the entire paper - not just isolated chunks.

3. **Practical value:** Researchers spend hours reading papers. A model that can accurately summarize, extract key findings, and answer questions about scientific literature has immediate utility.

4. **Data availability:** Multiple open-source datasets exist.

**The task:** Fine-tune Llama 3.1 70B to:
- Generate structured summaries of scientific papers
- Extract key contributions and methodologies
- Answer technical questions about paper content
- Identify relationships between papers (requires understanding context)

---

## Part 3: Dataset Preparation

### Available Datasets

We'll use a combination of open-source scientific paper datasets:

1. **arXiv Dataset** (Cornell University)
   - URL: https://www.kaggle.com/datasets/Cornell-University/arxiv
   - 2M+ papers across CS, Physics, Math
   - Includes abstracts and full text (where available)
   - License: CC0 (public domain)

2. **PubMed Central** (NIH)
   - URL: https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/
   - 3M+ biomedical papers
   - Full text with structured metadata
   - License: Various open licenses

3. **S2ORC** (Semantic Scholar)
   - URL: https://github.com/allenai/s2orc
   - 81M+ papers with abstracts
   - Rich citation network
   - License: ODC-BY

4. **SciBERT Papers** (AllenAI)
   - URL: https://huggingface.co/datasets/allenai/scifact
   - Scientific papers with claims and evidence
   - Good for training evidence extraction
   - License: Apache 2.0

### Data Preparation Pipeline

Here's complete code to download, process, and format the data:

```python
# data_preparation.py
import json
import random
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
import tiktoken

# Initialize tokenizer for length estimation
enc = tiktoken.encoding_for_model("gpt-4")

def count_tokens(text):
    """Estimate token count"""
    return len(enc.encode(text))

def download_arxiv_data(output_dir="./data", sample_size=50000):
    """Download and process arXiv dataset"""
    print("Downloading arXiv dataset...")
    
    # Load from HuggingFace (smaller, curated version)
    dataset = load_dataset("scientific_papers", "arxiv", split="train")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    processed_data = []
    
    for item in tqdm(dataset.select(range(min(sample_size, len(dataset)))):
        abstract = item['abstract']
        article = item['article']
        
        # Filter by length (want substantial papers)
        token_count = count_tokens(article)
        if token_count < 1000 or token_count > 15000:
            continue
        
        # Create instruction-following format
        # Task 1: Summarization
        summary_example = {
            "instruction": "Summarize the following scientific paper, highlighting key contributions, methodology, and results.",
            "input": article,
            "output": abstract  # Abstract serves as ground truth summary
        }
        processed_data.append(summary_example)
        
        # Task 2: Key findings extraction (synthesize from abstract)
        findings = extract_key_findings(abstract)
        if findings:
            findings_example = {
                "instruction": "Extract the key findings and contributions from this scientific paper.",
                "input": article,
                "output": findings
            }
            processed_data.append(findings_example)
    
    # Save to JSONL
    output_file = output_dir / "arxiv_processed.jsonl"
    with open(output_file, 'w') as f:
        for item in processed_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Processed {len(processed_data)} examples")
    print(f"Saved to {output_file}")
    return output_file

def extract_key_findings(abstract):
    """Extract structured findings from abstract (simplified)"""
    # In production, use more sophisticated extraction
    # For now, extract sentences with key phrases
    key_phrases = ['we show', 'we demonstrate', 'we propose', 
                   'our results', 'we find', 'we present']
    
    sentences = abstract.split('. ')
    findings = [s for s in sentences if any(phrase in s.lower() for phrase in key_phrases)]
    
    if len(findings) >= 2:
        return " ".join(findings)
    return None

def create_qa_pairs(output_dir="./data", num_samples=10000):
    """Create question-answering pairs from papers"""
    # This would use a more sophisticated approach in production
    # For demonstration, we'll create template-based QA
    
    dataset = load_dataset("scientific_papers", "arxiv", split="train")
    output_dir = Path(output_dir)
    
    qa_data = []
    
    for item in tqdm(dataset.select(range(num_samples))):
        article = item['article']
        abstract = item['abstract']
        
        # Generate different types of questions
        questions = [
            ("What is the main contribution of this paper?", abstract),
            ("What methodology does this paper use?", extract_methodology(article)),
            ("What are the key results presented?", extract_results(abstract)),
        ]
        
        for question, answer in questions:
            if answer and len(answer) > 50:  # Filter low-quality answers
                qa_data.append({
                    "instruction": question,
                    "input": article,
                    "output": answer
                })
    
    output_file = output_dir / "arxiv_qa.jsonl"
    with open(output_file, 'w') as f:
        for item in qa_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Created {len(qa_data)} QA pairs")
    return output_file

def extract_methodology(text):
    """Extract methodology section (simplified)"""
    # Look for methodology indicators
    method_keywords = ['methods', 'methodology', 'approach', 'implementation']
    sentences = text.split('. ')
    
    method_sentences = []
    in_method_section = False
    
    for sentence in sentences:
        if any(keyword in sentence.lower() for keyword in method_keywords):
            in_method_section = True
        
        if in_method_section:
            method_sentences.append(sentence)
            if len(method_sentences) >= 5:  # Get ~5 sentences
                break
    
    return ". ".join(method_sentences) if method_sentences else None

def extract_results(abstract):
    """Extract results from abstract"""
    sentences = abstract.split('. ')
    result_keywords = ['result', 'achieve', 'performance', 'accuracy', 
                       'improvement', 'outperform']
    
    results = [s for s in sentences if any(kw in s.lower() for kw in result_keywords)]
    return ". ".join(results) if results else None

def split_train_val_test(input_file, train_ratio=0.8, val_ratio=0.1):
    """Split data into train/val/test sets"""
    with open(input_file, 'r') as f:
        data = [json.loads(line) for line in f]
    
    random.shuffle(data)
    
    total = len(data)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    
    # Save splits
    base_path = Path(input_file).parent
    
    for split_name, split_data in [('train', train_data), 
                                     ('val', val_data), 
                                     ('test', test_data)]:
        output_file = base_path / f"{split_name}.jsonl"
        with open(output_file, 'w') as f:
            for item in split_data:
                f.write(json.dumps(item) + '\n')
        print(f"{split_name}: {len(split_data)} examples")

def format_for_llama(input_file, output_file):
    """Format data for Llama instruction format"""
    with open(input_file, 'r') as f:
        data = [json.loads(line) for line in f]
    
    formatted_data = []
    
    for item in data:
        # Llama 3.1 instruction format
        formatted = {
            "text": f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific paper analysis assistant. Provide accurate, detailed responses based on the paper content.<|eot_id|><|start_header_id|>user<|end_header_id|>

{item['instruction']}

Paper content:
{item['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{item['output']}<|eot_id|>"""
        }
        formatted_data.append(formatted)
    
    with open(output_file, 'w') as f:
        for item in formatted_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Formatted {len(formatted_data)} examples for Llama")

if __name__ == "__main__":
    # Run the complete pipeline
    print("=" * 50)
    print("Scientific Paper Dataset Preparation")
    print("=" * 50)
    
    # Step 1: Download and process arXiv data
    arxiv_file = download_arxiv_data(sample_size=50000)
    
    # Step 2: Create QA pairs
    qa_file = create_qa_pairs(num_samples=10000)
    
    # Step 3: Combine datasets
    print("\nCombining datasets...")
    combined_data = []
    for file in [arxiv_file, qa_file]:
        with open(file, 'r') as f:
            combined_data.extend([json.loads(line) for line in f])
    
    combined_file = Path("./data/combined.jsonl")
    with open(combined_file, 'w') as f:
        for item in combined_data:
            f.write(json.dumps(item) + '\n')
    
    # Step 4: Split into train/val/test
    print("\nSplitting data...")
    split_train_val_test(combined_file)
    
    # Step 5: Format for Llama
    print("\nFormatting for Llama 3.1...")
    for split in ['train', 'val', 'test']:
        format_for_llama(
            f"./data/{split}.jsonl",
            f"./data/{split}_formatted.jsonl"
        )
    
    print("\n" + "=" * 50)
    print("Dataset preparation complete!")
    print("=" * 50)
    print("\nReady files:")
    print("- ./data/train_formatted.jsonl")
    print("- ./data/val_formatted.jsonl")
    print("- ./data/test_formatted.jsonl")
```

**Run the pipeline:**

```bash
python data_preparation.py
```

This will create formatted datasets ready for fine-tuning. Expected output:
- ~40K training examples
- ~5K validation examples
- ~5K test examples

---

## Part 4: Approach 1 - Axolotl

Axolotl is a production-ready fine-tuning framework with extensive configuration options. It's the most "batteries-included" approach.

### Installation

```bash
# Create environment
conda create -n axolotl python=3.11 -y
conda activate axolotl

# Clone Axolotl
git clone https://github.com/OpenAccess-AI-Collective/axolotl
cd axolotl

# Install dependencies
pip install packaging ninja
pip install -e '.[flash-attn,deepspeed]'

# For DGX Spark ARM64, ensure you have correct CUDA paths
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### Configuration File

Create `llama70b_qlora_scientific.yml`:

```yaml
# Base model configuration
base_model: meta-llama/Meta-Llama-3.1-70B-Instruct
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

# Trust remote code (needed for some models)
trust_remote_code: true

# Load in 4-bit for QLoRA
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true  # Applies to all linear layers

# Which modules to adapt
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

# Data configuration
datasets:
  - path: ./data/train_formatted.jsonl
    type: completion  # We're doing completion-style training
    field: text  # The field containing our formatted text

# Validation dataset
val_set_size: 0.01  # Use 1% for validation during training
eval_steps: 100
save_steps: 500

# Training hyperparameters
sequence_len: 8192  # Long context for scientific papers!
sample_packing: false  # Keep papers intact
pad_to_sequence_len: true

# Batch size configuration (critical for DGX Spark)
micro_batch_size: 1  # Process one sample at a time
gradient_accumulation_steps: 8  # Effective batch size = 8
eval_batch_size: 1

# Optimizer settings
optimizer: adamw_torch
lr_scheduler: cosine
learning_rate: 0.0002
weight_decay: 0.0
max_grad_norm: 1.0

# Training duration
num_epochs: 3
warmup_steps: 100

# Memory optimizations (essential!)
gradient_checkpointing: true
flash_attention: true
bf16: true  # Use bfloat16 for better numerical stability
fp16: false
tf32: true  # Use TF32 for matrix multiplications

# Gradient checkpointing settings
gradient_checkpointing_kwargs:
  use_reentrant: false  # More memory efficient

# Logging
output_dir: ./outputs/llama70b-scientific
logging_steps: 10
save_total_limit: 3  # Keep only 3 checkpoints

# W&B logging (optional)
wandb_project: llama-70b-scientific-papers
wandb_entity: your_username  # Change this
wandb_watch: false  # Don't log gradients (too much data)

# Special tokens
special_tokens:
  pad_token: <|end_of_text|>

# DGX Spark specific optimizations
device_map: auto
max_memory:
  0: 120GiB  # Leave 8GB for OS/overhead

# Training stability
save_safetensors: true
```

**Key parameters explained:**

- `lora_r: 16` - Rank of 16 provides good balance between capacity and efficiency
- `lora_alpha: 32` - Twice the rank (standard scaling)
- `sequence_len: 8192` - Long context enables understanding full papers
- `gradient_accumulation_steps: 8` - Effective batch size of 8 with minimal memory
- `flash_attention: true` - Essential for long context windows
- `gradient_checkpointing: true` - Saves ~50% memory during training

### Training Command

```bash
# Start training
accelerate launch -m axolotl.cli.train llama70b_qlora_scientific.yml

# Or with specific GPU selection (if multi-GPU)
CUDA_VISIBLE_DEVICES=0 accelerate launch -m axolotl.cli.train llama70b_qlora_scientific.yml
```

### Monitoring Training

Axolotl provides detailed logging. You'll see:

```
[INFO] Loading model meta-llama/Meta-Llama-3.1-70B-Instruct in 4-bit...
[INFO] Model loaded. Memory usage: 38.5 GB
[INFO] Adding LoRA adapters (r=16, alpha=32)...
[INFO] Trainable parameters: 104,857,600 (0.15% of total)
[INFO] Starting training...

Epoch 1/3
Step 10/15000: loss=2.341, lr=0.00002, memory=45.2GB
Step 20/15000: loss=2.187, lr=0.00004, memory=45.3GB
...
```

**Expected training time:** ~48-72 hours for 3 epochs on DGX Spark (depends on dataset size and sequence length).

### Inference with Fine-Tuned Model

```python
# test_axolotl_model.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from peft import PeftModel

# Load base model
model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading base model in 4-bit...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

# Load LoRA adapters
print("Loading fine-tuned adapters...")
model = PeftModel.from_pretrained(
    base_model,
    "./outputs/llama70b-scientific/checkpoint-5000"  # Adjust checkpoint number
)

# Test with a scientific paper (truncated for example)
test_paper = """
Title: Attention Is All You Need

Abstract: The dominant sequence transduction models are based on complex 
recurrent or convolutional neural networks... [paper content continues]
"""

prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific paper analysis assistant. Provide accurate, detailed responses based on the paper content.<|eot_id|><|start_header_id|>user<|end_header_id|>

Summarize the following scientific paper, highlighting key contributions, methodology, and results.

Paper content:
{test_paper}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

# Generate
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

---

## Part 5: Approach 2 - Unsloth

Unsloth is optimized for speed. It includes custom CUDA kernels that make training 2-5x faster than standard approaches.

### Installation

```bash
# Create new environment
conda create -n unsloth python=3.11 -y
conda activate unsloth

# Install Unsloth
pip install "unsloth[cu121] @ git+https://github.com/unslothai/unsloth.git"

# Additional dependencies
pip install datasets trl transformers
```

### Complete Training Script

```python
# train_with_unsloth.py
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

# Configuration
max_seq_length = 8192
model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
output_dir = "./outputs/unsloth-llama70b-scientific"

print("=" * 60)
print("Unsloth Fine-Tuning: Llama 3.1 70B for Scientific Papers")
print("=" * 60)

# Load model with Unsloth optimizations
print("\n[1/5] Loading model with Unsloth...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=torch.bfloat16,
    load_in_4bit=True,
    device_map="auto",
)

print(f"Model loaded. Memory usage: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# Add LoRA adapters
print("\n[2/5] Adding LoRA adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    use_gradient_checkpointing="unsloth",  # Unsloth's optimized checkpointing
    random_state=42,
)

# Count trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

# Load dataset
print("\n[3/5] Loading dataset...")
dataset = load_dataset('json', data_files={
    'train': './data/train_formatted.jsonl',
    'validation': './data/val_formatted.jsonl'
})

print(f"Training examples: {len(dataset['train']):,}")
print(f"Validation examples: {len(dataset['validation']):,}")

# Training arguments
print("\n[4/5] Configuring training...")
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    logging_steps=10,
    eval_steps=100,
    save_steps=500,
    save_total_limit=3,
    bf16=True,
    optim="adamw_torch",
    weight_decay=0.01,
    max_grad_norm=1.0,
    report_to="wandb",  # Optional: set to "none" to disable
    run_name="unsloth-llama70b-scientific",
    gradient_checkpointing=True,
    # DGX Spark optimizations
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
)

# Create trainer
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'],
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    args=training_args,
    packing=False,  # Don't pack multiple examples together
)

# Enable native Flash Attention 2 (if available)
model.config.use_cache = False  # Required for gradient checkpointing

print("\n[5/5] Starting training...")
print("-" * 60)

# Train!
trainer.train()

# Save final model
print("\n[✓] Training complete! Saving model...")
model.save_pretrained(f"{output_dir}/final_model")
tokenizer.save_pretrained(f"{output_dir}/final_model")

print(f"\nModel saved to: {output_dir}/final_model")
print("=" * 60)
print("Fine-tuning complete!")
print("=" * 60)
```

### Run Training

```bash
python train_with_unsloth.py
```

**Unsloth advantages:**
- 2-3x faster training than standard HuggingFace
- Lower memory usage with optimized kernels
- Simpler API - less configuration needed
- Built-in Flash Attention integration

**Expected speed:** ~30-45 hours for 3 epochs (vs 48-72 with standard training).

### Inference

```python
# test_unsloth_model.py
from unsloth import FastLanguageModel
import torch

# Load fine-tuned model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./outputs/unsloth-llama70b-scientific/final_model",
    max_seq_length=8192,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)

# Enable inference mode (2x faster)
FastLanguageModel.for_inference(model)

# Test
prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific paper analysis assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the main contribution of this paper?

[Paper content here]<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Part 6: Approach 3 - HuggingFace PEFT

The most flexible approach. Full control over every aspect of training.

### Installation

```bash
conda create -n peft python=3.11 -y
conda activate peft

pip install transformers datasets peft bitsandbytes accelerate trl wandb
```

### Complete Training Script

```python
# train_with_peft.py
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset
import os

# Suppress warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("=" * 70)
print("HuggingFace PEFT: Fine-Tuning Llama 3.1 70B for Scientific Papers")
print("=" * 70)

# Model configuration
model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
output_dir = "./outputs/peft-llama70b-scientific"

# Step 1: Configure 4-bit quantization
print("\n[1/7] Configuring 4-bit quantization...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",  # NormalFloat 4-bit
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,  # Double quantization for extra savings
)

# Step 2: Load model
print("\n[2/7] Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
)

print(f"Model loaded. GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# Step 3: Load tokenizer
print("\n[3/7] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Step 4: Prepare model for training
print("\n[4/7] Preparing model for k-bit training...")
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False  # Required for gradient checkpointing
model.config.pretraining_tp = 1

# Step 5: Configure LoRA
print("\n[5/7] Configuring LoRA...")
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj", 
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

# Apply LoRA
model = get_peft_model(model, peft_config)

# Print trainable parameters
model.print_trainable_parameters()
# Expected output: trainable params: 104,857,600 || all params: 70,553,939,968 || trainable%: 0.1487

# Step 6: Load dataset
print("\n[6/7] Loading dataset...")
dataset = load_dataset('json', data_files={
    'train': './data/train_formatted.jsonl',
    'validation': './data/val_formatted.jsonl'
})

print(f"Training samples: {len(dataset['train']):,}")
print(f"Validation samples: {len(dataset['validation']):,}")

# Step 7: Configure training
print("\n[7/7] Configuring trainer...")
training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    logging_steps=10,
    eval_steps=100,
    save_steps=500,
    save_total_limit=3,
    bf16=True,
    optim="paged_adamw_8bit",  # 8-bit Adam optimizer for memory savings
    weight_decay=0.01,
    max_grad_norm=1.0,
    group_by_length=False,
    report_to="wandb",
    run_name="peft-llama70b-scientific",
    # Performance optimizations
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    remove_unused_columns=False,
)

# Create trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'],
    peft_config=peft_config,
    dataset_text_field="text",
    max_seq_length=8192,
    tokenizer=tokenizer,
    args=training_args,
    packing=False,
)

# Start training
print("\n" + "=" * 70)
print("Starting training...")
print("=" * 70 + "\n")

trainer.train()

# Save model
print("\n[✓] Saving model...")
model.save_pretrained(f"{output_dir}/final_model")
tokenizer.save_pretrained(f"{output_dir}/final_model")

print("\n" + "=" * 70)
print("Training complete!")
print(f"Model saved to: {output_dir}/final_model")
print("=" * 70)
```

### Run Training

```bash
python train_with_peft.py
```

### Advanced: Custom Loss Function

One advantage of PEFT is easy customization. Here's how to add a custom loss function:

```python
# Custom trainer with weighted loss
from transformers import Trainer

class CustomTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        """Custom loss that weights scientific terms higher"""
        
        outputs = model(**inputs)
        logits = outputs.logits
        labels = inputs["labels"]
        
        # Standard cross-entropy
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )
        
        # Identify scientific terms (tokens with high IDF in scientific corpus)
        # This is a simplified example
        scientific_term_ids = {1234, 5678, 9012}  # Replace with actual IDs
        
        # Create weight mask
        weights = torch.ones_like(shift_labels, dtype=torch.float)
        for term_id in scientific_term_ids:
            weights[shift_labels == term_id] *= 2.0  # 2x weight for scientific terms
        
        # Apply weights
        weighted_loss = (loss * weights.view(-1)).mean()
        
        return (weighted_loss, outputs) if return_outputs else weighted_loss

# Use custom trainer
trainer = CustomTrainer(
    model=model,
    train_dataset=dataset['train'],
    # ... rest of config
)
```

---

## Part 7: Step-by-Step Deployment Workflow

Here's the complete end-to-end workflow:

### Step 1: Environment Setup

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install CUDA (if not already installed)
# For DGX Spark, CUDA should be pre-installed

# Verify CUDA
nvidia-smi
nvcc --version

# Install conda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash Miniconda3-latest-Linux-aarch64.sh
source ~/.bashrc
```

### Step 2: Install Dependencies

Choose one approach (Axolotl, Unsloth, or PEFT) and follow its installation instructions from earlier sections.

### Step 3: Download Base Model

```python
# download_model.py
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"

print("Downloading model...")
# This will cache the model locally
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("✓ Tokenizer downloaded")

# Note: Don't download the full model yet, we'll load it quantized during training
print("✓ Model will be loaded in 4-bit during training")
```

### Step 4: Prepare Dataset

```bash
# Run data preparation
python data_preparation.py

# Verify output
ls -lh ./data/
# Should see: train_formatted.jsonl, val_formatted.jsonl, test_formatted.jsonl
```

### Step 5: Configure Training

Edit the config file for your chosen framework (see Approaches 1-3 above).

**Key settings to adjust:**
- `micro_batch_size`: Start with 1, increase if memory allows
- `gradient_accumulation_steps`: Adjust for desired effective batch size
- `sequence_len`: 8192 for full papers, reduce if OOM
- `num_epochs`: 3 is good starting point
- `learning_rate`: 2e-4 is standard for LoRA

### Step 6: Launch Training

```bash
# Monitor GPU before starting
watch -n 1 nvidia-smi

# In another terminal, start training
# (Use appropriate command for your framework)

# For Axolotl:
accelerate launch -m axolotl.cli.train llama70b_qlora_scientific.yml

# For Unsloth:
python train_with_unsloth.py

# For PEFT:
python train_with_peft.py
```

### Step 7: Monitor Progress

```bash
# Monitor GPU usage
nvidia-smi dmon -s u

# Monitor training logs
tail -f outputs/*/training.log

# If using W&B, check dashboard at wandb.ai
```

### Step 8: Evaluate Results

```python
# evaluate_model.py
from transformers import AutoTokenizer
from peft import PeftModel, AutoModelForCausalLM
import torch
from datasets import load_dataset
from tqdm import tqdm
import json

# Load base model and adapters
print("Loading model...")
model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
adapter_path = "./outputs/peft-llama70b-scientific/final_model"  # Adjust path

tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
model = PeftModel.from_pretrained(base_model, adapter_path)

# Load test set
print("Loading test data...")
test_data = load_dataset('json', data_files='./data/test_formatted.jsonl', split='train')

# Evaluate on sample
results = []
for i, example in enumerate(tqdm(test_data.select(range(100)))):  # Test on 100 examples
    prompt = example['text'].split('<|start_header_id|>assistant<|end_header_id|>')[0]
    prompt += '<|start_header_id|>assistant<|end_header_id|>\n\n'
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    ground_truth = example['text'].split('<|start_header_id|>assistant<|end_header_id|>')[-1]
    
    results.append({
        'prompt': prompt,
        'generated': generated,
        'ground_truth': ground_truth
    })

# Save results
with open('evaluation_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"Evaluated {len(results)} examples. Results saved to evaluation_results.json")
```

### Step 9: Merge LoRA Adapters

```python
# merge_adapters.py
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

print("Loading base model...")
model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
adapter_path = "./outputs/peft-llama70b-scientific/final_model"

base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Merging adapters into base model...")
model = model.merge_and_unload()

print("Saving merged model...")
output_dir = "./outputs/llama70b-scientific-merged"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"✓ Merged model saved to {output_dir}")
```

### Step 10: Quantize for Inference

Convert to GGUF format for fast inference with llama.cpp:

```bash
# Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

# Convert model to GGUF
python convert.py ../outputs/llama70b-scientific-merged/ \
    --outfile ../outputs/llama70b-scientific.gguf \
    --outtype f16

# Quantize to Q5_K_M (good quality/size balance)
./quantize ../outputs/llama70b-scientific.gguf \
    ../outputs/llama70b-scientific-Q5_K_M.gguf Q5_K_M

echo "✓ Quantized model ready for inference!"
```

### Step 11: Test Deployed Model

```bash
# Run inference with llama.cpp
./main -m ../outputs/llama70b-scientific-Q5_K_M.gguf \
    -p "Summarize this scientific paper: [paper content]" \
    -n 512 \
    -ngl 999  # Offload all layers to GPU
```

---

## Part 8: Creative Benchmark Experiments

Let's design experiments that showcase what the DGX Spark enables.

### Experiment 1: Context Length Scaling

**Hypothesis:** Training with longer contexts improves understanding of full papers.

```python
# experiment_context_length.py
import subprocess
import time
import json
from pathlib import Path

# Test different context lengths
context_lengths = [2048, 4096, 8192, 16384]

results = []

for ctx_len in context_lengths:
    print(f"\n{'='*60}")
    print(f"Training with context length: {ctx_len}")
    print('='*60)
    
    # Modify config
    config_path = "experiment_config.yml"
    with open(config_path, 'r') as f:
        config = f.read()
    
    # Update sequence length
    config = config.replace(
        f"sequence_len: {8192}",
        f"sequence_len: {ctx_len}"
    )
    
    with open(config_path, 'w') as f:
        f.write(config)
    
    # Train for limited steps (e.g., 500 steps for comparison)
    start_time = time.time()
    
    subprocess.run([
        "accelerate", "launch", "-m", "axolotl.cli.train",
        config_path
    ])
    
    train_time = time.time() - start_time
    
    # Measure memory usage (from logs)
    # Evaluate on test set
    # ... evaluation code ...
    
    results.append({
        'context_length': ctx_len,
        'train_time_minutes': train_time / 60,
        'peak_memory_gb': peak_memory,  # Extract from nvidia-smi logs
        'eval_loss': eval_loss,
        'samples_per_second': samples_per_sec
    })

# Save results
with open('context_length_experiment.json', 'w') as f:
    json.dump(results, f, indent=2)

# Plot results
import matplotlib.pyplot as plt

ctx_lens = [r['context_length'] for r in results]
times = [r['train_time_minutes'] for r in results]
memory = [r['peak_memory_gb'] for r in results]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(ctx_lens, times, marker='o')
ax1.set_xlabel('Context Length')
ax1.set_ylabel('Training Time (minutes)')
ax1.set_title('Training Time vs Context Length')
ax1.grid(True)

ax2.plot(ctx_lens, memory, marker='o', color='orange')
ax2.set_xlabel('Context Length')
ax2.set_ylabel('Peak Memory (GB)')
ax2.set_title('Memory Usage vs Context Length')
ax2.grid(True)

plt.tight_layout()
plt.savefig('context_length_scaling.png', dpi=300)
print("✓ Plot saved to context_length_scaling.png")
```

**Expected findings:**
- 2048 tokens: Fast, but truncates most papers
- 4096 tokens: Reasonable for abstracts/introductions
- 8192 tokens: Captures full papers, optimal balance
- 16384 tokens: Best quality, but 2x memory and slower

### Experiment 2: LoRA Rank Analysis

**Hypothesis:** Higher rank improves quality but increases training time.

```python
# experiment_lora_rank.py
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import time

model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct"
ranks = [8, 16, 32, 64, 128]

results = []

for rank in ranks:
    print(f"\nTesting LoRA rank: {rank}")
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_4bit=True,
        device_map="auto"
    )
    
    # Configure LoRA
    peft_config = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,  # Keep alpha = 2*r ratio
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    model = get_peft_model(model, peft_config)
    
    # Count parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    # Measure training step time
    dummy_input = torch.randint(0, 32000, (1, 2048)).cuda()
    dummy_labels = dummy_input.clone()
    
    # Warmup
    for _ in range(5):
        outputs = model(dummy_input, labels=dummy_labels)
        loss = outputs.loss
        loss.backward()
    
    # Measure
    torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(10):
        outputs = model(dummy_input, labels=dummy_labels)
        loss = outputs.loss
        loss.backward()
    
    torch.cuda.synchronize()
    step_time = (time.time() - start) / 10
    
    results.append({
        'rank': rank,
        'trainable_params': trainable,
        'trainable_percent': 100 * trainable / total,
        'step_time_sec': step_time,
        'memory_mb': torch.cuda.memory_allocated() / 1e6
    })
    
    print(f"  Trainable: {trainable:,} ({100*trainable/total:.3f}%)")
    print(f"  Step time: {step_time:.3f}s")
    print(f"  Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")
    
    # Clean up
    del model
    torch.cuda.empty_cache()

# Print summary table
print("\n" + "="*70)
print("LoRA Rank Analysis Summary")
print("="*70)
print(f"{'Rank':<10}{'Params':<15}{'Percent':<12}{'Step Time':<15}{'Memory':<10}")
print("-"*70)

for r in results:
    print(f"{r['rank']:<10}{r['trainable_params']:<15,}{r['trainable_percent']:<12.3f}"
          f"{r['step_time_sec']:<15.3f}{r['memory_mb']/1000:<10.2f}")

# Save results
import json
with open('lora_rank_analysis.json', 'w') as f:
    json.dump(results, f, indent=2)
```

**Expected findings:**
- r=8: Fastest, minimal quality
- r=16: Good balance (recommended)
- r=32: Better quality, 50% slower
- r=64: Diminishing returns
- r=128: Not worth the cost

### Experiment 3: Framework Speed Comparison

**Hypothesis:** Unsloth is fastest, followed by Axolotl, then vanilla PEFT.

```python
# experiment_framework_comparison.py
import subprocess
import time
import json

frameworks = [
    {
        'name': 'Axolotl',
        'command': ['accelerate', 'launch', '-m', 'axolotl.cli.train', 
                    'configs/axolotl_config.yml'],
        'steps': 100
    },
    {
        'name': 'Unsloth',
        'command': ['python', 'train_with_unsloth_limited.py'],
        'steps': 100
    },
    {
        'name': 'PEFT',
        'command': ['python', 'train_with_peft_limited.py'],
        'steps': 100
    }
]

results = []

for framework in frameworks:
    print(f"\n{'='*60}")
    print(f"Benchmarking: {framework['name']}")
    print('='*60)
    
    # Run training for limited steps
    start_time = time.time()
    
    result = subprocess.run(
        framework['command'],
        capture_output=True,
        text=True
    )
    
    elapsed = time.time() - start_time
    
    # Parse output for metrics
    output = result.stdout
    
    # Extract tokens/sec (example pattern matching)
    import re
    tps_match = re.search(r'(\d+\.?\d*)\s+tokens?/s', output)
    tokens_per_sec = float(tps_match.group(1)) if tps_match else None
    
    # Extract final loss
    loss_match = re.search(r'loss[:\s]+(\d+\.?\d*)', output)
    final_loss = float(loss_match.group(1)) if loss_match else None
    
    results.append({
        'framework': framework['name'],
        'total_time_min': elapsed / 60,
        'time_per_step_sec': elapsed / framework['steps'],
        'tokens_per_sec': tokens_per_sec,
        'final_loss': final_loss,
        'steps': framework['steps']
    })
    
    print(f"✓ Completed in {elapsed/60:.2f} minutes")

# Create comparison table
print("\n" + "="*70)
print("Framework Performance Comparison")
print("="*70)
print(f"{'Framework':<15}{'Time/Step':<15}{'Tokens/sec':<15}{'Speedup':<10}")
print("-"*70)

baseline = results[2]['time_per_step_sec']  # PEFT as baseline

for r in results:
    speedup = baseline / r['time_per_step_sec']
    print(f"{r['framework']:<15}{r['time_per_step_sec']:<15.3f}"
          f"{r['tokens_per_sec'] or 'N/A':<15}{speedup:<10.2f}x")

# Save results
with open('framework_comparison.json', 'w') as f:
    json.dump(results, f, indent=2)

# Plot
import matplotlib.pyplot as plt

names = [r['framework'] for r in results]
times = [r['time_per_step_sec'] for r in results]

plt.figure(figsize=(10, 6))
plt.bar(names, times, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
plt.ylabel('Time per Step (seconds)')
plt.title('Training Speed Comparison')
plt.grid(axis='y', alpha=0.3)

for i, (name, time) in enumerate(zip(names, times)):
    plt.text(i, time + 0.1, f'{time:.2f}s', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('framework_comparison.png', dpi=300)
print("✓ Chart saved to framework_comparison.png")
```

**Expected findings:**
- Unsloth: 2-3x faster than vanilla PEFT
- Axolotl: 1.5-2x faster (optimized defaults)
- PEFT: Baseline, most flexible

### Experiment 4: Batch Size Optimization

**Hypothesis:** Larger effective batch size (via gradient accumulation) improves convergence.

```python
# experiment_batch_size.py
from transformers import TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch

# Test configurations
configs = [
    {'micro_batch': 1, 'grad_accum': 1},   # Effective batch = 1
    {'micro_batch': 1, 'grad_accum': 4},   # Effective batch = 4
    {'micro_batch': 1, 'grad_accum': 8},   # Effective batch = 8
    {'micro_batch': 1, 'grad_accum': 16},  # Effective batch = 16
    {'micro_batch': 2, 'grad_accum': 4},   # Effective batch = 8 (if memory allows)
]

results = []

for config in configs:
    print(f"\nTesting: micro_batch={config['micro_batch']}, "
          f"grad_accum={config['grad_accum']}")
    
    effective_batch = config['micro_batch'] * config['grad_accum']
    
    try:
        # Configure training
        training_args = TrainingArguments(
            output_dir=f"./outputs/batch_exp_{effective_batch}",
            per_device_train_batch_size=config['micro_batch'],
            gradient_accumulation_steps=config['grad_accum'],
            max_steps=500,  # Train for fixed steps
            # ... other args ...
        )
        
        # Train
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset
        )
        
        train_result = trainer.train()
        
        results.append({
            'micro_batch_size': config['micro_batch'],
            'grad_accum_steps': config['grad_accum'],
            'effective_batch_size': effective_batch,
            'final_loss': train_result.training_loss,
            'train_time_min': train_result.metrics['train_runtime'] / 60,
            'samples_per_sec': train_result.metrics['train_samples_per_second'],
            'success': True
        })
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"  ✗ OOM with this configuration")
            results.append({
                **config,
                'effective_batch_size': effective_batch,
                'success': False,
                'error': 'OOM'
            })
            torch.cuda.empty_cache()
        else:
            raise

# Analyze results
print("\n" + "="*70)
print("Batch Size Optimization Results")
print("="*70)
print(f"{'Effective Batch':<18}{'Final Loss':<15}{'Samples/sec':<15}{'Status'}")
print("-"*70)

for r in results:
    if r['success']:
        print(f"{r['effective_batch_size']:<18}{r['final_loss']:<15.4f}"
              f"{r['samples_per_sec']:<15.2f}✓")
    else:
        print(f"{r['effective_batch_size']:<18}{'N/A':<15}{'N/A':<15}✗ OOM")

# Save results
with open('batch_size_experiment.json', 'w') as f:
    json.dump(results, f, indent=2)
```

**Expected findings:**
- Batch size 1: Unstable, noisy gradients
- Batch size 4-8: Good balance
- Batch size 16+: Best convergence, but slower

---

## Part 9: DGX Spark Specific Optimizations

### Leveraging Unified Memory

The DGX Spark's unified memory architecture means CPU and GPU share the same memory pool. This enables unique optimizations:

```python
# Use CPU offloading for less frequently accessed layers
from accelerate import init_empty_weights, load_checkpoint_and_dispatch

with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config)

# Custom device map: keep most layers on GPU, offload embeddings to CPU
device_map = {
    'model.embed_tokens': 'cpu',
    'model.layers.0': 'cuda:0',
    'model.layers.1': 'cuda:0',
    # ... most layers on GPU ...
    'model.layers.78': 'cuda:0',
    'model.layers.79': 'cuda:0',
    'model.norm': 'cuda:0',
    'lm_head': 'cpu',  # Output layer on CPU
}

model = load_checkpoint_and_dispatch(
    model,
    checkpoint=model_path,
    device_map=device_map
)
```

### ARM64 Considerations

The DGX Spark uses ARM architecture. Some optimizations:

```bash
# Ensure using ARM-optimized libraries
pip install --no-cache-dir torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# Compile with ARM optimizations
export CFLAGS="-march=armv8.2-a+fp16+rcpc+dotprod+crypto"
export CXXFLAGS="-march=armv8.2-a+fp16+rcpc+dotprod+crypto"

# Build Flash Attention from source with ARM optimizations
git clone https://github.com/Dao-AILab/flash-attention
cd flash-attention
python setup.py install
```

### CUDA Settings for Blackwell

```python
# Enable TF32 for faster matmuls (Blackwell supports this)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Enable Flash Attention 2
model.config.use_flash_attention_2 = True

# Optimize memory allocation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
```

### Optimal Hyperparameters

Based on the unified memory architecture:

```yaml
# Recommended settings for DGX Spark
micro_batch_size: 1
gradient_accumulation_steps: 8
sequence_len: 8192  # Take advantage of 128GB
gradient_checkpointing: true
flash_attention: true
bf16: true  # Better than fp16 on Blackwell
optimizer: adamw_8bit  # Paged optimizer saves memory
```

### Memory Profiling

Monitor memory usage during training:

```python
# memory_profiler.py
import torch
import time
from datetime import datetime

def log_memory(prefix=""):
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    free = (torch.cuda.get_device_properties(0).total_memory - 
            torch.cuda.memory_reserved()) / 1e9
    
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {prefix}")
    print(f"  Allocated: {allocated:.2f} GB")
    print(f"  Reserved:  {reserved:.2f} GB")
    print(f"  Free:      {free:.2f} GB")
    print(f"  Total:     {(allocated + free):.2f} GB")

# Use during training
log_memory("Before model load")
model = load_model()
log_memory("After model load")
# ...
```

### Performance Monitoring

```bash
# Monitor GPU utilization
nvidia-smi dmon -s umct -d 1

# Monitor system memory
watch -n 1 free -h

# Profile CUDA kernels
nsys profile --trace=cuda,nvtx python train.py
```

---

## Part 10: Results and Analysis

### Training Metrics

**Expected performance on DGX Spark:**

| Metric | Value |
|--------|-------|
| Model | Llama 3.1 70B |
| Quantization | 4-bit (QLoRA) |
| LoRA Rank | 16 |
| Sequence Length | 8192 |
| Batch Size (effective) | 8 |
| Memory Usage | 42-48 GB |
| Training Time/Epoch | ~16-24 hours |
| Total Training Time (3 epochs) | 48-72 hours |
| Tokens/second (training) | ~1,200-1,800 |
| Cost | $0 (local) vs ~$400-600 (cloud A100) |

### Memory Profile

```
Model Weights (4-bit):     35.0 GB
LoRA Adapters:              0.2 GB
Optimizer States:           0.8 GB
Gradients:                  0.2 GB
Activations (per sample):   4.0 GB
CUDA Overhead:              2.0 GB
-----------------------------------
Total Peak:               ~42.2 GB
```

### Loss Curves

Expected training dynamics:

```
Epoch 1: Starting loss ~2.5, ending ~1.8
Epoch 2: Starting loss ~1.8, ending ~1.5
Epoch 3: Starting loss ~1.5, ending ~1.3
```

### Quality Comparison

**Before fine-tuning:**
```
Prompt: "Summarize this paper about attention mechanisms..."
Output: [Generic summary, misses key technical details]
```

**After fine-tuning:**
```
Prompt: "Summarize this paper about attention mechanisms..."
Output: [Detailed technical summary with methodology, 
         architecture details, and quantitative results]
```

### Cost Analysis

**Cloud training (A100 80GB):**
- Hourly rate: ~$3.00/hour
- Training time: ~40 hours (faster GPU, but slower due to network)
- Total cost: ~$120 per training run
- Data transfer: Additional $$$

**DGX Spark (local):**
- Hardware cost: $4,000 (one-time)
- Electricity: ~$5 per training run (240W × 72h)
- Total cost: $5 per run after initial investment
- Data transfer: $0 (local)

**Break-even:** After ~30 training runs

---

## Part 11: Troubleshooting

### Out of Memory (OOM)

**Symptoms:** `CUDA out of memory` error

**Solutions:**
```python
# 1. Reduce batch size
micro_batch_size: 1
gradient_accumulation_steps: 4  # Instead of 8

# 2. Reduce sequence length
sequence_len: 4096  # Instead of 8192

# 3. Enable gradient checkpointing (if not already)
gradient_checkpointing: true

# 4. Use 8-bit optimizer
optimizer: "paged_adamw_8bit"

# 5. Reduce LoRA rank
lora_r: 8  # Instead of 16

# 6. Clear cache between runs
torch.cuda.empty_cache()
```

### Slow Training

**Symptoms:** <500 tokens/sec

**Solutions:**
```python
# 1. Enable Flash Attention
flash_attention: true

# 2. Check TF32 is enabled
torch.backends.cuda.matmul.allow_tf32 = True

# 3. Use compiled mode (PyTorch 2.0+)
model = torch.compile(model)

# 4. Optimize data loading
dataloader_num_workers: 4
dataloader_pin_memory: true

# 5. Profile to find bottlenecks
python -m torch.utils.bottleneck train.py
```

### Poor Convergence

**Symptoms:** Loss not decreasing or oscillating

**Solutions:**
```python
# 1. Reduce learning rate
learning_rate: 0.0001  # Instead of 0.0002

# 2. Add warmup
warmup_steps: 200  # Instead of 100

# 3. Increase batch size (via grad accumulation)
gradient_accumulation_steps: 16

# 4. Check data quality
# Verify dataset doesn't have errors or duplicates

# 5. Adjust LoRA alpha
lora_alpha: 16  # Reduce if model is unstable
```

### CUDA Errors on ARM64

**Symptoms:** Random CUDA errors, crashes

**Solutions:**
```bash
# 1. Update CUDA drivers
sudo apt update && sudo apt upgrade nvidia-driver-535

# 2. Reinstall PyTorch with correct ARM64 build
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# 3. Set memory allocator
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# 4. Disable some optimizations
flash_attention: false  # Try without Flash Attention
```

### Adapter Merging Issues

**Symptoms:** Model quality degraded after merging

**Solutions:**
```python
# 1. Ensure correct dtype during merge
model = model.merge_and_unload()
model = model.to(torch.bfloat16)  # Match training dtype

# 2. Verify adapter path is correct
print(adapter_model.peft_config)

# 3. Don't quantize before merging
# Load base model in FP16/BF16, not 4-bit

# 4. Test adapters before merging
# Generate some samples with adapters loaded
# Verify quality before proceeding with merge
```

---

## Part 12: Next Steps

### Improving the Model

1. **Collect more domain-specific data**
   - Add papers from your specific field
   - Create synthetic QA pairs
   - Include multi-turn conversations

2. **Experiment with different LoRA configurations**
   - Try rank 32 or 64 for quality
   - Adapt more layers (including MLP layers)
   - Use different alpha values

3. **Fine-tune in stages**
   - Stage 1: Broad scientific understanding (many domains)
   - Stage 2: Domain-specific fine-tuning (your specialty)
   - Stage 3: Task-specific fine-tuning (Q&A, summarization, etc.)

4. **Use reinforcement learning**
   - RLHF or DPO to align with human preferences
   - Reward model for scientific accuracy

### Deploying the Model

```python
# Option 1: llama.cpp for fast inference
# (See Step 10 above)

# Option 2: vLLM for high-throughput serving
pip install vllm
vllm serve ./outputs/llama70b-scientific-merged \
    --dtype bfloat16 \
    --max-model-len 8192

# Option 3: Text Generation Inference (TGI)
docker run --gpus all \
    -p 8080:80 \
    -v ./outputs:/models \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id /models/llama70b-scientific-merged \
    --max-input-length 8192
```

### Integration Ideas

```python
# Web API with FastAPI
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class PaperRequest(BaseModel):
    paper_text: str
    task: str  # "summarize", "extract_methods", "qa"
    question: str = None

@app.post("/analyze")
async def analyze_paper(request: PaperRequest):
    prompt = create_prompt(request.paper_text, request.task, request.question)
    response = model.generate(prompt)
    return {"result": response}

# Run with: uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## Part 13: Teaser for Article 3

In the next article, we'll build on this foundation to create something even more ambitious: **a multi-agent coding team that collaborates to build applications from scratch**.

We'll use the DGX Spark's 128GB memory to run **multiple specialized agents concurrently**:
- Architect agent (plans system design)
- Developer agents (write code in parallel)
- Tester agent (writes and runs tests)
- Reviewer agent (code review)

These agents will communicate, debate technical decisions, and iteratively improve the codebase—all locally, all private.

**Sneak peek:**
```python
# Example of what we'll build
agents = {
    'architect': load_model("llama-70b-coder"),
    'dev_frontend': load_model("llama-70b-webdev"),
    'dev_backend': load_model("llama-70b-backend"),
    'tester': load_model("llama-70b-testing"),
    'reviewer': load_model("llama-70b-reviewer")
}

# Task: Build a full-stack web application
app = build_with_agents(
    agents=agents,
    spec="Create a real-time chat application with user authentication",
    max_iterations=10
)
```

We'll explore AutoGen, CrewAI, and custom orchestration frameworks. We'll benchmark how many concurrent agents the DGX Spark can handle and measure the quality of code produced by AI teams vs. individual models.

Stay tuned!

---

## Conclusion

You've now learned everything you need to fine-tune a 70B parameter model on your desk. The DGX Spark's unified memory architecture makes this possible, and techniques like QLoRA and gradient checkpointing make it practical.

**What you've accomplished:**
- ✓ Understood the mathematics of LoRA and QLoRA
- ✓ Prepared a scientific paper dataset
- ✓ Trained with three different frameworks
- ✓ Ran creative benchmark experiments
- ✓ Optimized for DGX Spark hardware
- ✓ Deployed a production-ready model

The era of desktop AI supercomputing is here. What will you build?

---

## Resources

**Code Repository:** [github.com/yourname/dgx-spark-fine-tuning]

**Datasets:**
- arXiv: https://www.kaggle.com/datasets/Cornell-University/arxiv
- S2ORC: https://github.com/allenai/s2orc
- SciFact: https://huggingface.co/datasets/allenai/scifact

**Frameworks:**
- Axolotl: https://github.com/OpenAccess-AI-Collective/axolotl
- Unsloth: https://github.com/unslothai/unsloth
- PEFT: https://github.com/huggingface/peft

**Further Reading:**
- QLoRA Paper: https://arxiv.org/abs/2305.14314
- LoRA Paper: https://arxiv.org/abs/2106.09685
- Flash Attention: https://arxiv.org/abs/2205.14135

---

**Next Article:** Building a Multi-Agent Coding Team (Coming in 2 weeks)

**Questions?** Drop a comment or reach out on [LinkedIn/Twitter]

#LocalAI #FineTuning #MachineLearning #NVIDIADGXSpark
