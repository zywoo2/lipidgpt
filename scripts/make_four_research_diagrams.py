from pathlib import Path
from typing import Union

from PIL import Image, ImageDraw, ImageFont


W, H = 1920, 1080


def load_font(size: int) -> Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]:
    candidates = [
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color=(60, 95, 155), w=8):
    draw.line((x1, y1, x2, y2), fill=color, width=w)
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    l = 22
    a1 = (x2 - l * math.cos(ang - 0.45), y2 - l * math.sin(ang - 0.45))
    a2 = (x2 - l * math.cos(ang + 0.45), y2 - l * math.sin(ang + 0.45))
    draw.polygon([(x2, y2), a1, a2], fill=color)


def draw_box(draw: ImageDraw.ImageDraw, rect, title, detail, head_f, text_f, fill):
    x1, y1, x2, y2 = rect
    draw.rounded_rectangle(rect, radius=24, fill=fill, outline=(90, 120, 170), width=4)
    draw.text((x1 + 22, y1 + 18), title, font=head_f, fill=(24, 42, 77))
    draw.text((x1 + 24, y1 + 90), detail, font=text_f, fill=(38, 38, 38))


def new_canvas():
    img = Image.new("RGB", (W, H), (247, 250, 255))
    draw = ImageDraw.Draw(img)
    for i in range(160):
        c = 255 - int(i * 0.2)
        draw.line((0, i, W, i), fill=(c, c + 1, 255))
    return img, draw


def make_diagram_1(out_dir: Path, title_f, head_f, text_f):
    img, d = new_canvas()
    d.text((70, 45), "研究内容1：需求到目标的形式化", font=title_f, fill=(20, 38, 70))

    draw_box(d, (120, 280, 600, 620), "输入需求", "组织靶向\n转染效率\n毒性约束", head_f, text_f, (232, 244, 255))
    draw_box(d, (720, 280, 1200, 620), "任务建模", "多目标优化\n约束条件定义", head_f, text_f, (225, 247, 236))
    draw_box(d, (1320, 280, 1800, 620), "输出指标", "可计算评分\n评价标准", head_f, text_f, (255, 242, 223))

    arrow(d, 600, 450, 720, 450)
    arrow(d, 1200, 450, 1320, 450)

    out = out_dir / "研究内容1-需求建模-示意图.jpg"
    img.save(out, quality=95)


def make_diagram_2(out_dir: Path, title_f, head_f, text_f):
    img, d = new_canvas()
    d.text((70, 45), "研究内容2：数据底座构建", font=title_f, fill=(20, 38, 70))

    draw_box(d, (120, 280, 540, 620), "公开数据", "LIPID MAPS\nChEMBL", head_f, text_f, (232, 244, 255))
    draw_box(d, (640, 280, 1060, 620), "数据处理", "清洗\n去重\n标准化", head_f, text_f, (225, 247, 236))
    draw_box(d, (1160, 280, 1580, 620), "结构表示", "头基/连接基/尾链\n片段化表达", head_f, text_f, (255, 242, 223))
    draw_box(d, (1680, 280, 1860, 620), "产物", "训练集", head_f, text_f, (255, 236, 236))

    arrow(d, 540, 450, 640, 450)
    arrow(d, 1060, 450, 1160, 450)
    arrow(d, 1580, 450, 1680, 450)

    out = out_dir / "研究内容2-数据底座-示意图.jpg"
    img.save(out, quality=95)


def make_diagram_3(out_dir: Path, title_f, head_f, text_f):
    img, d = new_canvas()
    d.text((70, 45), "研究内容3：条件可控生成", font=title_f, fill=(20, 38, 70))

    draw_box(d, (160, 280, 680, 620), "条件输入", "文本需求\n性能约束", head_f, text_f, (232, 244, 255))
    draw_box(d, (760, 280, 1280, 620), "生成模型", "条件编码 + 扩散\n候选结构采样", head_f, text_f, (225, 247, 236))
    draw_box(d, (1360, 280, 1840, 620), "候选分子", "多样性\n新颖性\n可用性", head_f, text_f, (255, 242, 223))

    arrow(d, 680, 450, 760, 450)
    arrow(d, 1280, 450, 1360, 450)

    out = out_dir / "研究内容3-可控生成-示意图.jpg"
    img.save(out, quality=95)


def make_diagram_4(out_dir: Path, title_f, head_f, text_f):
    img, d = new_canvas()
    d.text((70, 45), "研究内容4：验证与闭环优化", font=title_f, fill=(20, 38, 70))

    draw_box(d, (100, 280, 500, 620), "候选分子", "模型输出", head_f, text_f, (232, 244, 255))
    draw_box(d, (580, 280, 980, 620), "筛选", "规则 + 预测", head_f, text_f, (225, 247, 236))
    draw_box(d, (1060, 280, 1460, 620), "模拟验证", "GROMACS/分子模拟\n稳定性与相互作用", head_f, text_f, (255, 242, 223))
    draw_box(d, (1540, 280, 1860, 620), "反馈学习", "实验回流\n持续迭代", head_f, text_f, (255, 236, 236))

    arrow(d, 500, 450, 580, 450)
    arrow(d, 980, 450, 1060, 450)
    arrow(d, 1460, 450, 1540, 450)

    out = out_dir / "研究内容4-闭环优化-示意图.jpg"
    img.save(out, quality=95)


def main():
    out_dir = Path("doc")
    out_dir.mkdir(parents=True, exist_ok=True)

    title_f = load_font(64)
    head_f = load_font(42)
    text_f = load_font(34)

    make_diagram_1(out_dir, title_f, head_f, text_f)
    make_diagram_2(out_dir, title_f, head_f, text_f)
    make_diagram_3(out_dir, title_f, head_f, text_f)
    make_diagram_4(out_dir, title_f, head_f, text_f)

    print("CREATED:")
    for name in [
        "研究内容1-需求建模-示意图.jpg",
        "研究内容2-数据底座-示意图.jpg",
        "研究内容3-可控生成-示意图.jpg",
        "研究内容4-闭环优化-示意图.jpg",
    ]:
        print(out_dir / name)


if __name__ == "__main__":
    main()
