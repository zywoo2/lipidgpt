"""Generate 0531 weekly PPT with conversational style."""
import sys; sys.path.insert(0, '.')
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def add_slide(prs, title, items):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(9), Inches(0.6))
    txBox.text_frame.text = title
    txBox.text_frame.paragraphs[0].font.size = Pt(32)
    txBox.text_frame.paragraphs[0].font.bold = True

    y = 1.5
    for section, bullets in items:
        box = slide.shapes.add_textbox(Inches(0.8), Inches(y), Inches(8), Inches(0.4))
        box.text_frame.text = section
        box.text_frame.paragraphs[0].font.size = Pt(24)
        box.text_frame.paragraphs[0].font.bold = True
        y += 0.5
        for b in bullets:
            box = slide.shapes.add_textbox(Inches(1.2), Inches(y), Inches(7.5), Inches(0.3))
            box.text_frame.text = b
            box.text_frame.paragraphs[0].font.size = Pt(18)
            y += 0.35
        y += 0.15

prs = Presentation()

# Slide 1: Title
s = prs.slides.add_slide(prs.slide_layouts[6])
b = s.shapes.add_textbox(Inches(1), Inches(2.5), Inches(8), Inches(1))
b.text_frame.text = "本周工作进展"
b.text_frame.paragraphs[0].font.size = Pt(44)
b.text_frame.paragraphs[0].font.bold = True
b.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

# Slide 2: Progress
add_slide(prs, "本周工作进展", [
    ("进展一",
     [
         "接入了 RDKit，现在能判断候选分子到底合不合法了",
         "  - 之前只能看字符串像不像 SMILES，现在用真正的化学工具来验",
         "  - 能输出标准化 SMILES、分子量 MW、logP、原子数",
         "  - 不合法的分子会记下失败原因，方便后面优化生成策略",
     ]),
    ("进展二",
     [
         "项目搬到 GitHub 了，为服务器训练做准备",
         "  - 仓库地址：github.com/zywoo2/lipidgpt",
         "  - 大数据文件（raw/processed/fragments）没上传，标注数据保留了",
         "  - 服务器上一行 git clone 就能开始训练",
     ]),
    ("进展三",
     [
         "Module B（LLM 微调）迁移到服务器的准备工作做完了",
         "  - 配置切到了 Qwen3.5-4B，也留了 9B 的备选方案",
         "  - 500 条标注数据、训练代码、LoRA 配置都已经在仓库里",
         "  - 下一步就是连上 GPU 开跑",
     ]),
])

# Slide 3: Next steps
add_slide(prs, "下周计划", [
    ("计划一",
     [
         "在服务器上把 Module B 真正跑起来",
         "  - git clone 代码，装好 torch、transformers、peft",
         "  - 用 Qwen3.5-4B + 4-bit QLoRA 做 LoRA 微调",
         "  - 拿 500 条标注数据训练，看看条件映射准不准",
     ]),
    ("计划二",
     [
         "Module C 的报告加几个关键指标",
         "  - 加上 RDKit 的合法率、唯一率、新颖率",
         "  - 列一下不合法分子的主要失败原因，针对性改进",
     ]),
    ("计划三",
     [
         "Module D 验证模块开个头",
         "  - 搭一个候选筛选的中间表",
         "  - 按合法性+条件匹配分排个序，输出 Top-N",
     ]),
])

out = "组会and周报/李佳硕+20260531+周报.pptx"
prs.save(out)
print(f"Done: {out}")
