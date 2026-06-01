# LipidGPT 项目推进计划

## 项目当前状态评估

✅ **已完成的工作：**
- 完整的项目架构设计
- 模块化代码结构（数据管道、条件编码器、扩散生成器、验证、排序、主动学习）
- 配置文件系统
- 测试框架
- 文档和脚本

⚠️ **待完成的工作：**
- 安装完整的机器学习依赖
- 配置GPU环境（可选）
- 运行完整的数据管道
- 训练和优化模型
- 生成和验证脂质分子

## 第一步：环境设置

### 1.1 创建和激活Conda环境
```bash
conda env create -f environment.yml
conda activate lipidgpt
```

### 1.2 安装项目包
```bash
pip install -e .
```

### 1.3 安装GPU支持（可选，推荐）
```bash
bash scripts/install_training_deps.sh
```

### 1.4 验证安装
```bash
python scripts/test_setup.py
```

## 第二步：数据准备

### 2.1 同步公共数据
```bash
# 同步LIPID MAPS和ChEMBL数据
python -m src.data_pipeline.sync_public_data --raw-dir data/raw --chembl-limit 20

# 或者使用脚本
./scripts/sync_public_data.sh
```

### 2.2 运行数据管道
```bash
python -m src.main --config configs/default.yaml
```

## 第三步：模型训练和生成

### 3.1 条件编码器训练（Module B）
编辑 `configs/default.yaml` 启用半监督学习：
```yaml
semi_supervised:
  enabled: true
  unsupervised_fraction: 0.8
  supervised_fraction: 0.2
```

### 3.2 扩散生成器训练（Module C）
编辑 `configs/default.yaml` 启用真实训练：
```yaml
module_c_config:
  real_training: true
  num_epochs: 10
  batch_size: 32
  learning_rate: 0.001
```

### 3.3 运行完整管道
```bash
python -m src.main --config configs/default.yaml
```

## 第四步：验证和优化

### 4.1 验证生成的分子
- 使用Agile预测验证物化性质
- 使用分子动力学模拟验证稳定性
- 人工审查生成的分子结构

### 4.2 主动学习循环
- 基于不确定性采样选择新样本
- 人工标注高不确定性样本
- 重新训练模型

## 配置优化建议

### GPU配置（如有GPU）
```yaml
module_b_config:
  preset: "qwen3_5_9b"
  model_name: "Qwen/Qwen3.5-9B"
  adapter_use_4bit: true
  adapter_gradient_checkpointing: true
  adapter_batch_size: 2
  adapter_grad_accum_steps: 8
  adapter_lr: 0.00015

module_c_config:
  device: "cuda"
  batch_size: 64  # 增加批次大小
```

### 数据增强
```yaml
data:
  chembl_limit_per_query: 50  # 增加数据量
  pubchem_limit_per_query: 30
  include_pubchem: true
```

## 监控和调试

### 日志和报告
- 检查 `data/processed/` 目录下的报告文件
- 查看 `data/generated/` 目录下的生成结果
- 使用TensorBoard监控训练过程

### 常见问题排查
1. **依赖问题**：运行 `python scripts/test_setup.py`
2. **数据问题**：检查 `data/raw/` 目录是否有CSV文件
3. **内存问题**：减小批次大小或启用梯度检查点
4. **GPU问题**：确保CUDA驱动正确安装

## 下一步开发重点

### 短期目标（1-2周）
- [ ] 完成首次数据管道运行
- [ ] 生成第一批脂质分子候选物
- [ ] 建立基本的验证流程

### 中期目标（2-4周）
- [ ] 优化条件编码器性能
- [ ] 改进扩散生成质量
- [ ] 建立主动学习循环

### 长期目标（1-2月）
- [ ] 生成高质量的脂质分子库
- [ ] 建立完整的验证和筛选流程
- [ ] 准备论文和专利申请材料

## 技术支持

- 查看详细文档：`docs/` 目录
- 运行测试：`pytest tests/`
- 问题报告：GitHub Issues

---

**最后更新：** 2026-05-20
**项目版本：** v0.1.0