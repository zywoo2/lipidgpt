# LipidGPT 训练模块使用指南

本指南说明如何使用 Module B（条件编码器 LoRA 微调）和 Module C（扩散生成模型）的真实训练功能。

## 目录
1. [已完成的工作](#已完成的工作)
2. [安装依赖](#安装依赖)
3. [模拟模式测试](#模拟模式测试)
4. [真实训练](#真实训练)
5. [下一步建议](#下一步建议)

---

## 已完成的工作

### Module B（条件编码器）
- ✅ 创建真实 LoRA 微调代码 (`adapter_trainer_real.py`)
- ✅ 更新 `adapter_trainer.py` 支持模拟/真实训练切换
- ✅ 支持 QLoRA（4-bit 量化）用于大模型训练

### Module C（扩散生成器）
- ✅ 创建真实扩散模型 (`diffusion_model.py`)
- ✅ 实现 Transformer 去噪模型
- ✅ 实现离散扩散过程（前向/反向）
- ✅ 更新 `digress_scaffold.py` 支持模拟/真实训练切换

### 配置文件
- ✅ 更新 `configs/default.yaml` 添加真实训练参数
- ✅ 创建依赖安装脚本 `scripts/install_training_deps.sh`
- ✅ 创建测试脚本 `scripts/test_training.py`

---

## 安装依赖

### 方法 1：使用安装脚本（推荐）

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
bash scripts/install_training_deps.sh
```

### 方法 2：手动安装

激活 conda 环境后，安装以下包：

```bash
# 激活环境
conda activate lipidgpt

# 安装 PyTorch (根据您的 GPU 选择版本)
# CPU 版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装 transformers 和 peft (Module B)
pip install transformers peft accelerate bitsandbytes

# 安装 datasets (数据处理)
pip install datasets

# 安装 RDKit (SMILES 验证，可选)
pip install rdkit-pypi

# 安装其他工具
pip install tqdm tensorboard
```

---

## 模拟模式测试

模拟模式不需要 GPU，可以快速验证代码流程是否正常。

### 测试 Module B（条件编码器）

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
python scripts/test_training.py --mode simulation --module b
```

### 测试 Module C（扩散生成器）

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
python scripts/test_training.py --mode simulation --module c
```

### 测试所有模块

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
python scripts/test_training.py --mode simulation --module all
```

---

## 真实训练

### Module B：LoRA 微调

#### 方法 1：通过配置文件启用

编辑 `configs/default.yaml`：

```yaml
semi_supervised:
  enabled: true

module_b_config:
  model_name: "Qwen/Qwen2.5-14B"  # 或 "Qwen/Qwen2.5-3B" 用于测试
  training_strategy: "lora"
  adapter_rank: 16
  adapter_alpha: 32
  adapter_dropout: 0.05
  adapter_lr: 0.0002
  adapter_warmup_steps: 100
  adapter_max_steps: 800
```

然后运行：

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
python -m src.main --config configs/default.yaml
```

#### 方法 2：直接调用训练函数

```python
from pathlib import Path
from src.condition_encoder.adapter_trainer_real import run_real_adapter_training

summary = run_real_adapter_training(
    output_dir=Path("data/generated/condition_encoder_adapter"),
    supervised_path=Path("data/labeled/text_condition_pairs.jsonl"),
    unsupervised_path=Path("data/processed/lipids_processed.csv"),
    model_name="Qwen/Qwen2.5-3B",  # 使用小模型测试
    training_strategy="lora",
    adapter_rank=8,
    max_steps=100,
    batch_size=1,
    use_4bit=False,  # CPU/MPS 测试时设为 False
    device="auto",
)
```

### Module C：扩散生成训练

#### 方法 1：通过配置文件启用

编辑 `configs/default.yaml`：

```yaml
module_c_config:
  mode: "digress_discrete_scaffold"
  target_candidates: 120
  max_sequence_length: 96
  diffusion_steps: 20
  real_training: true  # 启用真实训练
  num_epochs: 10
  batch_size: 32
  learning_rate: 0.001
  device: "auto"  # 会自动选择 cuda/mps/cpu
```

然后运行：

```bash
cd /Users/lijiashuo/Desktop/lipidgpt
python -m src.main --config configs/default.yaml
```

#### 方法 2：直接调用训练函数

```python
from src.diffusion_generator.digress_scaffold import run_digress_scaffold

artifacts = run_digress_scaffold(
    smiles_pool=["CCN(CC)CCOC(=O)CCCCCCCC", ...],  # 你的 SMILES 列表
    target_candidates=120,
    max_len=96,
    diffusion_steps=20,
    beta_start=0.02,
    beta_end=0.25,
    seed=42,
    real_training=True,
    num_epochs=10,
    batch_size=32,
    learning_rate=1e-3,
    device="auto",
    checkpoint_dir="data/generated/diffusion_checkpoints",
)
```

---

## 预期输出

### Module B 训练输出

```
Using device: cuda
Loading model: Qwen/Qwen2.5-3B
Preparing training data...
Trainable parameters: 8,388,608 (0.52% of all parameters)
Starting training...
Step 1/100, Loss: 1.2345
Step 10/100, Loss: 0.9876
...
Training completed. Adapter saved to: data/generated/condition_encoder_adapter/20260427T...
```

### Module C 训练输出

```
Training on device: cuda
Dataset size: 49560
Vocab size: 512
Max SMILES length: 96
Starting training...
Epoch 1/10, Loss: 2.3456
Epoch 2/10, Loss: 1.9876
...
Training completed!
Final model saved: data/generated/diffusion_checkpoints/final_model.pt

Generating 120 candidates...
Generated 120 candidates (real diffusion)
```

---

## 下一步建议

### 短期（本周）
1. ✅ **安装依赖**：运行 `bash scripts/install_training_deps.sh`
2. ✅ **测试模拟模式**：确保代码流程正确
3. ⚠️ **准备 GPU 环境**：Module B 需要 GPU（推荐使用 QLoRA + 4-bit 量化）
4. ⚠️ **准备训练数据**：
   - Module B：增加 `text_condition_pairs.jsonl` 的标注样本（目标：100+）
   - Module C：确保 `lipids_processed.csv` 有足够多的高质量 SMILES

### 中期（2-4 周）
1. **训练 Module B**：
   - 使用 100-200 个标注样本训练 LoRA 适配器
   - 评估文本→条件的映射准确率
   - 迭代标注（主动学习）
2. **训练 Module C**：
   - 使用所有 49,560 个 SMILES 训练扩散模型
   - 生成候选分子
   - 评估化学合法性（使用 RDKit）
3. **实现 Module D（验证）**：
   - AGILE 快速打分
   - MD 验证（可选）

### 长期（1-2 个月）
1. **端到端管线集成**
2. **主动学习循环**
3. **实验验证**

---

## 常见问题

### Q1: 我的机器没有 GPU，可以训练吗？
**A**: 可以，但只能训练小模型：
- Module B：使用 Qwen2.5-0.5B 或 1.5B
- Module C：可以减少模型大小（`d_model=128, n_layers=3`）

### Q2: 训练需要多长时间？
**A**: 取决于数据和硬件：
- Module B（100 样本，Qwen2.5-3B，GPU）：~10 分钟
- Module C（49,560 SMILES，GPU）：~1-2 小时

### Q3: 如何检查训练是否正常工作？
**A**: 查看输出：
- Loss 应该逐渐下降
- 检查生成的候选分子是否合理（Module C）
- 查看保存的 checkpoint 文件

### Q4: 我可以只训练一个模块吗？
**A**: 可以！编辑 `configs/default.yaml`，设置：
```yaml
pipeline:
  run_data_pipeline: true
  run_condition_encoder: true   # Module B
  run_diffusion_generator: false  # 跳过 Module C
  run_validation: false
  run_ranking: false
  run_active_learning: false
```

---

## 文件清单

### 新增/修改的文件

1. `src/condition_encoder/adapter_trainer_real.py` - 真实 LoRA 训练
2. `src/condition_encoder/adapter_trainer.py` - 更新支持真实/模拟模式
3. `src/diffusion_generator/diffusion_model.py` - 真实扩散模型
4. `src/diffusion_generator/digress_scaffold.py` - 更新支持真实/模拟模式
5. `src/diffusion_generator/pipeline.py` - 更新支持新配置
6. `configs/default.yaml` - 添加真实训练参数
7. `scripts/install_training_deps.sh` - 依赖安装脚本
8. `scripts/test_training.py` - 测试脚本
9. `docs/training_guide.md` - 本使用指南

---

**祝训练顺利！** 如有问题，请查看输出日志或联系开发者。
