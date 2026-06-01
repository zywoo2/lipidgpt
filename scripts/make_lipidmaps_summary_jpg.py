from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int):
    candidates = [
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def pct_str(num: int, den: int) -> str:
    if den == 0:
        return "0.0%"
    return f"{(num / den) * 100:.1f}%"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data/raw/lipidmaps_lmsd.csv"
    out_path = root / "doc/lipidmaps抓取数据示意图-高清.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing file: {csv_path}")

    df = pd.read_csv(csv_path)
    n = len(df)

    source_id_nonnull = int(df["source_id"].notna().sum()) if "source_id" in df.columns else 0
    inchi_nonnull = int(df["inchi_key"].notna().sum()) if "inchi_key" in df.columns else 0
    smiles_nonnull = int(df["smiles"].notna().sum()) if "smiles" in df.columns else 0
    obsolete_nonnull = int(df["obsolete_id"].notna().sum()) if "obsolete_id" in df.columns else 0

    smiles_len = df["smiles"].astype(str).str.len() if "smiles" in df.columns else pd.Series(dtype=int)
    median_len = int(smiles_len.median()) if len(smiles_len) else 0
    p90_len = int(smiles_len.quantile(0.9)) if len(smiles_len) else 0

    type_series = (
        df["source_id"].astype(str).str.slice(0, 4).value_counts().head(6)
        if "source_id" in df.columns
        else pd.Series(dtype=int)
    )

    W, H = 3840, 2160
    img = Image.new("RGB", (W, H), (246, 249, 255))
    d = ImageDraw.Draw(img)

    title_f = load_font(82)
    head_f = load_font(44)
    text_f = load_font(32)
    small_f = load_font(28)

    # Title
    d.text((100, 50), "LIPID MAPS 抓取数据示意图", font=title_f, fill=(24, 42, 77))
    d.text((100, 150), "用于开题汇报：数据来源、处理路径与关键统计（基于当前本地抓取结果）", font=head_f, fill=(45, 80, 130))

    # Left flow panel
    d.rounded_rectangle((80, 280, 1800, 1940), radius=24, fill=(232, 242, 255), outline=(90, 120, 170), width=4)
    d.text((120, 320), "一、数据流转路径", font=head_f, fill=(30, 58, 100))

    flow_boxes = [
        (140, 420, 1740, 620, "1) 数据源", "LIPID MAPS LMSD (CC0 TSV)"),
        (140, 700, 1740, 900, "2) 原始落盘", "data/raw/lipidmaps_lmsd.csv"),
        (140, 980, 1740, 1180, "3) 模块A处理", "清洗 / 去重 / 质控 / 片段分解"),
        (140, 1260, 1740, 1460, "4) 结构化产物", "processed + fragments + report"),
    ]

    for x1, y1, x2, y2, t1, t2 in flow_boxes:
        d.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=(255, 255, 255), outline=(118, 145, 188), width=3)
        d.text((x1 + 24, y1 + 28), t1, font=text_f, fill=(22, 44, 82))
        d.text((x1 + 24, y1 + 90), t2, font=text_f, fill=(55, 55, 55))

    # Arrows
    for y in [620, 900, 1180]:
        d.line((940, y + 20, 940, y + 72), fill=(82, 118, 174), width=8)
        d.polygon([(940, y + 88), (920, y + 58), (960, y + 58)], fill=(82, 118, 174))

    d.text((120, 1560), "说明：该链路已在项目中打通，可直接供后续模块B/C使用。", font=small_f, fill=(60, 60, 60))

    # Right stats panel
    d.rounded_rectangle((1920, 280, 3760, 1940), radius=24, fill=(236, 250, 241), outline=(95, 150, 110), width=4)
    d.text((1960, 320), "二、当前抓取数据统计", font=head_f, fill=(36, 96, 56))

    stats = [
        f"总记录数: {n:,}",
        f"source_id 完整率: {pct_str(source_id_nonnull, n)}",
        f"InChIKey 完整率: {pct_str(inchi_nonnull, n)}",
        f"SMILES 完整率: {pct_str(smiles_nonnull, n)}",
        f"obsolete_id 非空占比: {pct_str(obsolete_nonnull, n)}",
        f"SMILES长度 中位数/P90: {median_len} / {p90_len}",
    ]

    y = 420
    for s in stats:
        d.rounded_rectangle((1970, y, 3710, y + 90), radius=14, fill=(255, 255, 255), outline=(150, 186, 158), width=2)
        d.text((2000, y + 24), s, font=text_f, fill=(30, 60, 38))
        y += 110

    # Bar chart for source_id prefixes
    d.text((1960, 1120), "三、记录前缀分布（Top6）", font=head_f, fill=(36, 96, 56))
    chart_x, chart_y = 2050, 1210
    chart_w, bar_h, gap = 1500, 72, 28

    if len(type_series) > 0:
        max_v = int(type_series.max())
        for i, (k, v) in enumerate(type_series.items()):
            y0 = chart_y + i * (bar_h + gap)
            d.text((1960, y0 + 18), str(k), font=text_f, fill=(40, 40, 40))
            bw = int((v / max_v) * chart_w) if max_v else 0
            d.rounded_rectangle((2100, y0 + 10, 2100 + bw, y0 + 10 + bar_h), radius=12, fill=(96, 159, 116), outline=(80, 135, 98), width=2)
            d.text((2120 + bw, y0 + 20), f"{v:,}", font=text_f, fill=(45, 45, 45))

    d.text((1960, 1860), "结论：LIPID MAPS 已提供高覆盖结构输入，可支撑模块A后续规则强化与候选生成。", font=small_f, fill=(56, 56, 56))

    img.save(out_path, quality=95)
    print(out_path)


if __name__ == "__main__":
    main()
