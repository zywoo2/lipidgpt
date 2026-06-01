#!/usr/bin/env python
"""
Generate weekly report PPT for LipidGPT project.
Format consistent with 20260419 weekly report.

Usage:
    python scripts/generate_weekly_ppt.py --week 20260427 --output "组会and周报/李佳硕+20260427+周报.pptx"
"""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor


def copy_slide_format(prs, reference_prs, slide_index):
    """Copy format from reference PPT slide."""
    ref_slide = reference_prs.slides[slide_index]
    new_slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    
    # Copy shapes from reference slide
    for shape in ref_slide.shapes:
        if shape.has_text_frame:
            # Create text box with same position and size
            left = Inches(shape.left.inches)
            top = Inches(shape.top.inches)
            width = Inches(shape.width.inches)
            height = Inches(shape.height.inches)
            
            new_shape = new_slide.shapes.add_textbox(left, top, width, height)
            new_shape.text = shape.text
            
            # Copy formatting
            if shape.text_frame.paragraphs:
                for i, para in enumerate(shape.text_frame.paragraphs):
                    if i < len(new_shape.text_frame.paragraphs):
                        new_para = new_shape.text_frame.paragraphs[i]
                        new_para.text = para.text
                        if para.font:
                            new_para.font.size = para.font.size
                            new_para.font.bold = para.font.bold
                            new_para.font.color.rgb = para.font.color.rgb if para.font.color else None
    
    return new_slide


def create_title_slide(prs, title_text):
    """Create title slide (same as 0419 format)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    
    # Add title text box (position estimated from 0419 format)
    left = Inches(1)
    top = Inches(2.5)
    width = Inches(8)
    height = Inches(1)
    
    title_box = slide.shapes.add_textbox(left, top, width, height)
    title_frame = title_box.text_frame
    title_frame.text = title_text
    title_frame.paragraphs[0].font.size = Pt(44)
    title_frame.paragraphs[0].font.bold = True
    title_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    
    return slide


def create_content_slide_custom(prs, title, content_items):
    """
    Create content slide with custom layout (same as 0419 format).
    
    Args:
        prs: Presentation object
        title: Slide title (e.g., "本周工作进展")
        content_items: List of (section_title, bullet_points) tuples
                      e.g., [("进展一", ["point 1", "point 2"]), ...]
    """
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    
    # Add title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_frame.paragraphs[0].font.size = Pt(32)
    title_frame.paragraphs[0].font.bold = True
    
    # Add content sections
    y_offset = 1.5
    for section_title, bullet_points in content_items:
        # Section title
        section_box = slide.shapes.add_textbox(Inches(0.8), Inches(y_offset), Inches(8), Inches(0.4))
        section_frame = section_box.text_frame
        section_frame.text = section_title
        section_frame.paragraphs[0].font.size = Pt(24)
        section_frame.paragraphs[0].font.bold = True
        
        y_offset += 0.5
        
        # Bullet points
        for point in bullet_points:
            point_box = slide.shapes.add_textbox(Inches(1.2), Inches(y_offset), Inches(7.5), Inches(0.3))
            point_frame = point_box.text_frame
            point_frame.text = point
            point_frame.paragraphs[0].font.size = Pt(18)
            y_offset += 0.35
        
        y_offset += 0.2  # Space between sections
    
    return slide


def create_weekly_report_ppt(output_path, week):
    """Create weekly report PPT with format consistent with 0419."""
    prs = Presentation()
    
    # Slide 1: Title (same as 0419 Slide 1)
    create_title_slide(prs, "本周工作进展")
    
    # Slide 2: This week's progress (same as 0419 Slide 2)
    create_content_slide_custom(
        prs,
        "本周工作进展",
        [
            (
                "进展一",
                [
                    "Module B（条件编码器）LoRA 微调实现 ✅",
                    "  - 实现真实 LoRA 微调代码 (adapter_trainer_real.py, 318 行)",
                    "  - 支持 Qwen2.5-14B 微调和 QLoRA 4-bit 量化",
                    "  - 实现指令微调格式 (instruction tuning)",
                    "  - 配置 LoRA 参数：Rank=16, Alpha=32, Dropout=0.05",
                    "  - 当前状态：80 个标注样本，脚手架模拟完成 (损失 1.19→0.23)",
                ]
            ),
            (
                "进展二",
                [
                    "Module C（扩散生成器）真实扩散模型实现 ✅",
                    "  - 实现 Transformer 去噪器 (6 层，256 维) (diffusion_model.py, 480 行)",
                    "  - 实现离散扩散过程 (前向加噪/反向去噪)",
                    "  - 实现余弦 beta 调度和反向扩散生成",
                    "  - 当前状态：49,560 个分子，待真实训练",
                ]
            ),
            (
                "进展三",
                [
                    "配置文件与工具脚本 ✅",
                    "  - 更新 configs/default.yaml 添加真实训练参数",
                    "  - 创建依赖安装脚本 (scripts/install_training_deps.sh)",
                    "  - 创建测试脚本 (scripts/test_training.py, 247 行)",
                    "  - 创建训练指南 (docs/training_guide.md, 317 行)",
                ]
            ),
        ]
    )
    
    # Slide 3: Next steps (same as 0419 Slide 3)
    create_content_slide_custom(
        prs,
        "下一步计划",
        [
            (
                "计划一",
                [
                    "环境准备 (优先级：高)",
                    "  - 安装训练依赖 (bash scripts/install_training_deps.sh)",
                    "  - 配置 GPU 环境 (CUDA 12.1 + 16GB 显存)",
                    "  - 测试模拟模式 (验证代码流程)",
                ]
            ),
            (
                "计划二",
                [
                    "Module B 真实训练 (优先级：高)",
                    "  - 增加标注样本 (目标：100-200 个)",
                    "  - 运行 LoRA 微调 (Qwen2.5-3B 或 14B)",
                    "  - 评估文本→条件映射准确率",
                ]
            ),
            (
                "计划三",
                [
                    "Module C 真实训练 (优先级：中)",
                    "  - 使用 49,560 个 SMILES 训练扩散模型",
                    "  - 生成候选分子 (目标：120 个)",
                    "  - 评估化学合法性 (RDKit)",
                ]
            ),
        ]
    )
    
    # Save presentation
    prs.save(output_path)
    print(f"PPT saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate weekly report PPT (format consistent with 0419)")
    parser.add_argument("--week", type=str, default="20260427", help="Week string (YYYYMMDD)")
    parser.add_argument(
        "--output",
        type=str,
        default="组会and周报/李佳硕+20260427+周报.pptx",
        help="Output PPT file path"
    )
    args = parser.parse_args()
    
    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create PPT
    create_weekly_report_ppt(str(output_path), args.week)
    
    print("\n" + "=" * 60)
    print("PPT 生成成功！(格式与 0419 周报一致)")
    print("=" * 60)
    print(f"文件路径: {output_path.absolute()}")
    print(f"幻灯片数量: 3")
    print("\n内容包括:")
    print("  1. 标题页 - 本周工作进展")
    print("  2. 本周工作进展 - 3 个主要进展")
    print("  3. 下一步计划 - 3 个下一步计划")
    print("=" * 60)


if __name__ == "__main__":
    main()
