from pathlib import Path
from typing import Union

from PIL import Image, ImageDraw, ImageFont


W, H = 3840, 2160
img = Image.new("RGB", (W, H), (246, 249, 255))
d = ImageDraw.Draw(img)


def _load_font(size: int) -> Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]:
    candidates = [
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


title_f = _load_font(108)
sub_f = _load_font(52)
head_f = _load_font(54)
text_f = _load_font(38)
badge_f = _load_font(34)


def box(x1, y1, x2, y2, title, lines, fill, outline=(88, 116, 168)):
    d.rounded_rectangle((x1, y1, x2, y2), radius=30, fill=fill, outline=outline, width=5)
    d.text((x1 + 26, y1 + 20), title, font=head_f, fill=(20, 40, 76))
    y = y1 + 98
    for line in lines:
        d.text((x1 + 34, y), line, font=text_f, fill=(30, 30, 30))
        y += 60


def arrow(x1, y1, x2, y2, color=(62, 98, 165), w=12, arrow_size=34):
    d.line((x1, y1, x2, y2), fill=color, width=w)
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    a1 = (x2 - arrow_size * math.cos(ang - 0.45), y2 - arrow_size * math.sin(ang - 0.45))
    a2 = (x2 - arrow_size * math.cos(ang + 0.45), y2 - arrow_size * math.sin(ang + 0.45))
    d.polygon([(x2, y2), a1, a2], fill=color)


# Header
# Add a subtle gradient band for projection readability.
for i in range(260):
    c = 255 - int(i * 0.14)
    d.line((0, i, W, i), fill=(c, c + 1, 255))

d.text((120, 60), "LipidGPT 项目架构（答辩版）", font=title_f, fill=(16, 34, 68))
d.text((120, 182), "主链路：A -> B -> C -> D -> E（E反馈到B）", font=sub_f, fill=(31, 68, 120))

# Top row
box(140, 360, 860, 760, "输入层", ["自然语言需求", "效率 / 毒性 / 组织约束"], (231, 243, 255))
box(980, 360, 1880, 900, "模块A 数据层", ["LIPID MAPS + ChEMBL", "清洗标准化 + 片段分解"], (225, 247, 236))
box(2020, 360, 2800, 760, "模块B 条件编码", ["文本 -> 条件向量", "生成控制信号"], (255, 242, 223))
box(2920, 360, 3700, 760, "模块C 分子生成", ["扩散模型生成候选", "可控性 + 多样性"], (255, 236, 236))

# Bottom row
box(2920, 1020, 3700, 1380, "模块D AGILE+MD", ["AGILE筛选并决策Top-N", "MD模拟验证"], (237, 241, 255))
box(2020, 1020, 2800, 1380, "模块E 反馈闭环", ["验证结果回流", "迭代优化策略"], (255, 248, 226))

# Global support
support_y1, support_y2 = 1500, 1780
d.rounded_rectangle((140, support_y1, 3700, support_y2), radius=26, fill=(244, 244, 244), outline=(130, 130, 130), width=4)
d.text((180, 1550), "工程保障（全局）: Conda统一环境  |  configs/default.yaml  |  pytest + 自动同步脚本", font=badge_f, fill=(66, 66, 66))

# Main arrows (thick for projection)
arrow(860, 560, 980, 560)
arrow(1880, 560, 2020, 560)
arrow(2800, 560, 2920, 560)
arrow(3310, 760, 3310, 1020)
arrow(2920, 1200, 2800, 1200)

# Feedback loop E -> B
arrow(2410, 1020, 2410, 840)
arrow(2410, 840, 2410, 760)

# Global support connectors
for x in [500, 1430, 2410, 3310]:
    arrow(x, support_y1, x, 1380, color=(138, 138, 138), w=7, arrow_size=24)

# Stage badge
d.rounded_rectangle((120, 1875, 3720, 2085), radius=24, fill=(238, 246, 255), outline=(122, 146, 182), width=4)
d.text((162, 1940), "阶段状态：模块A已落地；当前重点推进模块B/C/D/E联调与迭代闭环", font=badge_f, fill=(28, 52, 88))

out = Path("doc/项目架构图-答辩版-高清.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
img.save(out, quality=95)
print(out)
