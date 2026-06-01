"""把 0509 周报内容套到 0503 周报模板里，输出 0509 .pptx。

策略：
1. 直接打开 0503 .pptx 作为模板；
2. 找到每张 slide 上的"标题文本框"和"正文文本框"，替换文字；
3. 保留所有装饰图形（左侧形状、logo、分隔线等）不动。
"""
from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt, Inches

TEMPLATE = Path('/Users/lijiashuo/Desktop/lipidgpt/组会and周报/李佳硕+20260503+周报.pptx')
OUTPUT = Path('/Users/lijiashuo/Desktop/lipidgpt/组会and周报/李佳硕+20260509+周报.pptx')

# ---- 内容 ----
TITLE_PAGE_TEXT = '本周工作进展'

PROGRESS_TITLE = '本周工作进展'
PROGRESS_HEADING = '进展一 · 监督数据 + LoRA 适配 Qwen3.5'
PROGRESS_BULLETS = [
    '监督数据规模：80 → 160 → 500 条（+525%），4 类来源覆盖（standard_lipid_library / literature_insight / paper_derived_rule / pubchem_bootstrap）',
    'paper_derived_combo 410 条占 82%，构成主体；standard_lipid_library 16 条覆盖 MC3 / SM-102 / ALC-0315 等参考锚点',
    'LoRA 模块改造：基座由 Qwen2.5-14B 切到 Qwen3.5，新增 4B / 9B 双预设（MODEL_PRESETS 注册表）',
    'Qwen3.5 适配 6 处：多模态加载（AutoModelForImageTextToText）、target_modules="all-linear" 全覆盖 hybrid 注意力、apply_chat_template 替代硬编码 token、grad_ckpt + 4bit 9B 透传、save 路径修复',
    'configs/default.yaml 默认 4B（bf16 单卡 16G），9B 一行 preset 切换（QLoRA 24G+）',
    '测试覆盖：5/5 通过（4 个 design 用例 + 1 个 trainer 模拟管线）',
    '产出：6 面板监督数据组成示意图（监督数据组成示意图_20260509.png）+ 可复用绘图脚本',
]

PLAN_TITLE = '下一步计划'
PLAN_HEADING = '计划一 · 真实训练 + 数据继续扩充'
PLAN_BULLETS = [
    '结论：监督数据已达 500 条且 LoRA 模块完成 Qwen3.5 适配，具备真实微调启动条件',
    '下一步①：在 GPU 上跑 Qwen3.5-4B sanity（20 step，验证 forward + backward）',
    '下一步②：用 500 条监督数据跑完整 LoRA 微调（800 step），评估文本→条件映射准确率',
    '下一步③：监督数据冲到 800 条，重点补少数族群（alkyne linker / 低 pKa 段 / 肝外 target tissue）',
    '下一步④：视 4B 效果决定是否切到 9B 预设跑对照实验（仅改 yaml 一行 preset）',
    '下一步⑤：模块 C 用 49,560 个 SMILES 启动 DiGress 扩散预训练，目标生成 120 个候选分子',
]


def replace_text(text_frame, paragraphs_text, *, font_size=None):
    """把 text_frame 的内容替换成 paragraphs_text（list[str]），保留首段格式。"""
    if not paragraphs_text:
        return
    # 取出第一段作为模板（保留它的字体格式）
    first_para = text_frame.paragraphs[0]
    first_run = first_para.runs[0] if first_para.runs else None
    template_font = None
    if first_run is not None:
        template_font = {
            'name': first_run.font.name,
            'size': first_run.font.size,
            'bold': first_run.font.bold,
            'color_rgb': None,
        }
        try:
            if first_run.font.color and first_run.font.color.rgb is not None:
                template_font['color_rgb'] = first_run.font.color.rgb
        except (AttributeError, KeyError):
            pass

    # 清空 text_frame 中所有段落（保留 XML 元素以便复用第一个）
    tf_elem = text_frame._txBody
    # 先记下原本第一个 <a:p> 的属性节点（避免破坏 bullet/对齐设置）
    paras = list(tf_elem.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}p'))
    # 删除全部已有 p
    for p in paras:
        tf_elem.remove(p)

    # 重建段落
    for idx, line in enumerate(paragraphs_text):
        # 复制原第一段的 XML 框架（保留段落级属性，如缩进、bullet）
        p_template = deepcopy(paras[0])
        # 清空 run
        for r in list(p_template):
            tag = r.tag.split('}', 1)[-1]
            if tag in ('r', 'br', 'fld'):
                p_template.remove(r)
        tf_elem.append(p_template)

    # 现在重新拿到段落对象
    text_frame_paras = text_frame.paragraphs
    for para, line in zip(text_frame_paras, paragraphs_text):
        run = para.add_run()
        run.text = line
        if template_font:
            if template_font['name']:
                run.font.name = template_font['name']
            if font_size is not None:
                run.font.size = Pt(font_size)
            elif template_font['size']:
                run.font.size = template_font['size']
            if template_font['bold'] is not None:
                run.font.bold = template_font['bold']
            if template_font['color_rgb'] is not None:
                run.font.color.rgb = template_font['color_rgb']


def find_shape_by_name(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    return None


def main():
    prs = Presentation(str(TEMPLATE))

    # === Slide 1: 标题页 ===
    s1 = prs.slides[0]
    title_box = find_shape_by_name(s1, '文本框 6')
    if title_box and title_box.has_text_frame:
        replace_text(title_box.text_frame, [TITLE_PAGE_TEXT])

    # === Slide 2: 本周工作进展 ===
    s2 = prs.slides[1]
    head_box = find_shape_by_name(s2, '文本框 3')   # 顶部大标题
    sub_box = find_shape_by_name(s2, 'TextBox 2')    # "进展一"小标题
    body_box = find_shape_by_name(s2, '文本框 2')    # 正文 bullet
    if head_box and head_box.has_text_frame:
        replace_text(head_box.text_frame, [PROGRESS_TITLE])
    if sub_box and sub_box.has_text_frame:
        replace_text(sub_box.text_frame, [PROGRESS_HEADING])
    if body_box and body_box.has_text_frame:
        # 正文条目较多，撑高文本框 + 略缩字号防溢出
        body_box.top = Inches(1.33)
        body_box.height = Inches(4.10)
        body_box.width = Inches(8.20)
        replace_text(body_box.text_frame, [f'• {b}' for b in PROGRESS_BULLETS], font_size=11)

    # === Slide 3: 下一步计划 ===
    s3 = prs.slides[2]
    head_box = find_shape_by_name(s3, '文本框 3')
    sub_box = find_shape_by_name(s3, 'TextBox 7')
    body_box = find_shape_by_name(s3, '文本框 2')
    if head_box and head_box.has_text_frame:
        replace_text(head_box.text_frame, [PLAN_TITLE])
    if sub_box and sub_box.has_text_frame:
        replace_text(sub_box.text_frame, [PLAN_HEADING])
    if body_box and body_box.has_text_frame:
        body_box.top = Inches(1.56)
        body_box.height = Inches(3.90)
        body_box.width = Inches(8.20)
        replace_text(body_box.text_frame, [f'• {b}' for b in PLAN_BULLETS], font_size=12)

    prs.save(str(OUTPUT))
    print(f'[OK] saved -> {OUTPUT}')


if __name__ == '__main__':
    main()
