from pathlib import Path
from typing import Union

from PIL import Image, ImageDraw, ImageFont


W, H = 3840, 2160
img = Image.new("RGB", (W, H), (247, 250, 255))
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


title_f = _load_font(88)
head_f = _load_font(46)
text_f = _load_font(34)
small_f = _load_font(30)


def box(x1, y1, x2, y2, title, lines, fill, outline=(90, 120, 170)):
    d.rounded_rectangle((x1, y1, x2, y2), radius=28, fill=fill, outline=outline, width=4)
    d.text((x1 + 24, y1 + 18), title, font=head_f, fill=(24, 42, 77))
    y = y1 + 86
    for line in lines:
        d.text((x1 + 30, y), "- " + line, font=text_f, fill=(35, 35, 35))
        y += 48


def arrow(x1, y1, x2, y2, color=(70, 110, 170), w=8):
    d.line((x1, y1, x2, y2), fill=color, width=w)
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    L = 24
    a1 = (x2 - L * math.cos(ang - 0.45), y2 - L * math.sin(ang - 0.45))
    a2 = (x2 - L * math.cos(ang + 0.45), y2 - L * math.sin(ang + 0.45))
    d.polygon([(x2, y2), a1, a2], fill=color)


d.text((120, 60), "LipidGPT 项目架构示意图", font=title_f, fill=(20, 38, 70))
d.text((120, 170), "数据驱动的电离脂质智能设计闭环", font=head_f, fill=(40, 76, 126))

box(140, 320, 860, 690, "输入层", ["自然语言设计需求", "效率/毒性/组织约束"], (232, 244, 255))
box(
    980,
    320,
    1880,
    860,
    "模块A 数据层",
    ["公开源抓取：LIPID MAPS + ChEMBL", "清洗/去重/标准化", "片段分解：头部/连接器/尾链"],
    (227, 248, 237),
)
box(2020, 320, 2800, 690, "条件编码层（模块B）", ["文本需求 -> 条件向量", "连接生成器控制信号"], (255, 243, 224))
box(2920, 320, 3700, 690, "分子生成层（模块C）", ["扩散生成候选结构", "可控生成与多样性"], (255, 236, 236))
box(2920, 980, 3700, 1320, "模块D：AGILE筛选与MD验证体系", ["AGILE筛选+多目标决策", "MD模拟验证"], (238, 241, 255))
box(2020, 980, 2800, 1320, "模块E：反馈闭环", ["实验回流", "主动学习迭代优化"], (255, 248, 227))

# Global engineering support bar
d.rounded_rectangle((140, 1460, 3700, 1760), radius=24, fill=(244, 244, 244), outline=(140, 140, 140), width=4)
d.text((180, 1508), "工程保障（全局支撑）", font=head_f, fill=(65, 65, 65))
d.text((180, 1588), "- Conda环境统一   - 配置中心 configs/default.yaml   - pytest + 同步脚本", font=text_f, fill=(70, 70, 70))

arrow(860, 500, 980, 500)
arrow(1880, 500, 2020, 500)
arrow(2800, 500, 2920, 500)

# Keep flow coherent: C is directly above D.
arrow(3310, 690, 3310, 980)
arrow(2920, 1150, 2800, 1150)

# Feedback from E back to B.
arrow(2410, 980, 2410, 760)
arrow(2410, 760, 2410, 690)

# Engineering support affects all core modules.
for x, y in [(500, 690), (1430, 860), (2410, 1320), (3310, 1320)]:
    arrow(x, 1460, x, y, color=(130, 130, 130), w=5)

d.rounded_rectangle((120, 1850, 3720, 2080), radius=22, fill=(240, 245, 252), outline=(130, 150, 180), width=3)
d.text((150, 1872), "阶段状态：模块A已落地并接入公开源；当前重点推进模块B/C/D/E联调。", font=small_f, fill=(35, 50, 80))
d.text((150, 1932), "主链路：A -> B -> C -> D -> E，并由E反馈至B形成闭环优化。", font=small_f, fill=(35, 50, 80))

out = Path("doc/项目架构图-高清.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
img.save(out, quality=95)
print(out)
