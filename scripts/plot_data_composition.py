"""绘制监督数据组成示意图，保存到 组会and周报/ 目录。"""
import json
import collections
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams

# 字体设置（兼容 macOS 中文显示）
rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'Arial Unicode MS', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

DATA_PATH = Path('/Users/lijiashuo/Desktop/lipidgpt/data/labeled/text_condition_pairs.jsonl')
OUT_DIR = Path('/Users/lijiashuo/Desktop/lipidgpt/组会and周报')
OUT_DIR.mkdir(exist_ok=True)
OUT_PNG = OUT_DIR / '监督数据组成示意图_20260509.png'


def load_stats():
    head = collections.Counter()
    linker = collections.Counter()
    tail = collections.Counter()
    src = collections.Counter()
    te, tox = [], []
    total = 0
    with DATA_PATH.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            c = d.get('condition', {})
            for h in c.get('head_group', []) or []:
                head[h] += 1
            for l in c.get('linker', []) or []:
                linker[l] += 1
            t = c.get('tail_length')
            if t:
                tail[t] += 1
            if 'transfection_efficiency_target' in c:
                te.append(c['transfection_efficiency_target'])
            if 'toxicity_max' in c:
                tox.append(c['toxicity_max'])
            src[d.get('source', 'unknown')] += 1
            total += 1
    return total, src, head, linker, tail, te, tox


def merge_tail(tail_counter):
    """把繁杂的 tail_length 长尾合并到主桶。"""
    buckets = collections.Counter()
    for k, v in tail_counter.items():
        kl = k.lower()
        if kl.startswith('c8') or kl.startswith('c10'):
            buckets['C8–C10 / 短链'] += v
        elif kl.startswith('c12'):
            buckets['C12'] += v
        elif kl.startswith('c14'):
            buckets['C14'] += v
        elif kl.startswith('c15') or kl.startswith('c16'):
            buckets['C16'] += v
        elif kl.startswith('c18') or kl.startswith('c20'):
            buckets['C18+ / 长链'] += v
        elif 'branched' in kl:
            buckets['branched'] += v
        else:
            buckets['其他'] += v
    return buckets


def main():
    total, src, head, linker, tail, te, tox = load_stats()
    tail_merged = merge_tail(tail)

    # 来源中文标签
    src_label_map = {
        'paper_derived_combo': '论文衍生组合\n(paper_derived_combo)',
        'paper_derived_rule': '论文衍生规则\n(paper_derived_rule)',
        'standard_lipid_library': '标准脂质库\n(standard_lipid_library)',
        'pubchem_bootstrap': 'PubChem 引导\n(pubchem_bootstrap)',
        'literature_insight': '文献洞见\n(literature_insight)',
        'auto_balanced_expansion': '自动均衡扩充\n(auto_balanced_expansion)',
    }

    # 画布
    fig = plt.figure(figsize=(16, 11), dpi=140)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.55, 1.0, 1.0],
                          hspace=0.55, wspace=0.35,
                          left=0.06, right=0.97, top=0.93, bottom=0.06)

    # ====== 顶部总览条 ======
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis('off')
    ax_top.set_xlim(0, 10); ax_top.set_ylim(0, 3)
    ax_top.text(5, 2.55, 'LipidGPT · 监督数据组成示意图',
                ha='center', va='center', fontsize=22, fontweight='bold', color='#1f3a68')
    ax_top.text(5, 1.95,
                f'数据集：data/labeled/text_condition_pairs.jsonl   总样本数：{total} 条   '
                f'演进路径：80 → 160 → 500',
                ha='center', va='center', fontsize=13, color='#333')

    # 关键指标卡片
    cards = [
        ('总样本', f'{total}', '#3b6db8'),
        ('来源种类', f'{len(src)}', '#5aa473'),
        ('Head Group 类型', f'{len(head)}', '#b88a3b'),
        ('Linker 类型', f'{len(linker)}', '#a35891'),
        ('Tail 类型', f'{len(tail)}', '#4d8f9c'),
    ]
    card_w = 1.65; gap = 0.15
    total_w = card_w * len(cards) + gap * (len(cards) - 1)
    x0 = (10 - total_w) / 2
    for i, (lbl, val, color) in enumerate(cards):
        x = x0 + i * (card_w + gap)
        rect = mpatches.FancyBboxPatch((x, 0.2), card_w, 1.2,
                                        boxstyle='round,pad=0.02,rounding_size=0.12',
                                        facecolor=color, edgecolor='none', alpha=0.92)
        ax_top.add_patch(rect)
        ax_top.text(x + card_w / 2, 1.05, val, ha='center', va='center',
                    fontsize=20, fontweight='bold', color='white')
        ax_top.text(x + card_w / 2, 0.5, lbl, ha='center', va='center',
                    fontsize=11, color='white')

    # ====== 来源构成饼图 ======
    ax_src = fig.add_subplot(gs[1, 0])
    src_items = src.most_common()
    src_labels = [src_label_map.get(k, k) for k, _ in src_items]
    src_values = [v for _, v in src_items]
    colors_src = ['#3b6db8', '#5aa473', '#b88a3b', '#a35891', '#4d8f9c', '#c97a6f']
    total_src = sum(src_values)

    def _fmt(p):
        # 占比 < 4% 的扇区不在内部显示文字，避免重叠（外部 legend 已带数量）
        return f'{p:.1f}%\n({int(round(p*total_src/100))})' if p >= 4 else ''

    wedges, texts, autotexts = ax_src.pie(
        src_values, labels=None, colors=colors_src[:len(src_values)],
        autopct=_fmt,
        pctdistance=0.72, startangle=90,
        wedgeprops=dict(width=0.55, edgecolor='white', linewidth=1.5),
        textprops=dict(fontsize=9, color='white', fontweight='bold'),
    )
    ax_src.set_title('① 数据来源构成', fontsize=13, fontweight='bold', pad=10)
    ax_src.legend(wedges, [f'{lbl.split(chr(10))[0]} · {v}' for lbl, v in zip(src_labels, src_values)],
                  loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=8.5,
                  frameon=False)

    # ====== Head Group 横向条形图 ======
    ax_h = fig.add_subplot(gs[1, 1])
    items = head.most_common()
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    bars = ax_h.barh(names, vals, color='#b88a3b', alpha=0.88, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax_h.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                  f'{v}', va='center', fontsize=9, color='#333')
    ax_h.set_title('② Head Group 分布（多标签）', fontsize=13, fontweight='bold', pad=10)
    ax_h.set_xlabel('样本数', fontsize=10)
    ax_h.spines['top'].set_visible(False); ax_h.spines['right'].set_visible(False)
    ax_h.tick_params(axis='y', labelsize=9)

    # ====== Linker 横向条形图 ======
    ax_l = fig.add_subplot(gs[1, 2])
    items = linker.most_common()
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    bars = ax_l.barh(names, vals, color='#a35891', alpha=0.88, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax_l.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                  f'{v}', va='center', fontsize=9, color='#333')
    ax_l.set_title('③ Linker 分布（多标签）', fontsize=13, fontweight='bold', pad=10)
    ax_l.set_xlabel('样本数', fontsize=10)
    ax_l.spines['top'].set_visible(False); ax_l.spines['right'].set_visible(False)
    ax_l.tick_params(axis='y', labelsize=9)

    # ====== Tail Length 合并桶 ======
    ax_t = fig.add_subplot(gs[2, 0])
    order = ['C8–C10 / 短链', 'C12', 'C14', 'C16', 'C18+ / 长链', 'branched', '其他']
    names = [k for k in order if tail_merged.get(k, 0) > 0]
    vals = [tail_merged[k] for k in names]
    palette = ['#9ec5e8', '#6fa8dc', '#3b6db8', '#1f3a68', '#0d1d3a', '#888', '#bbb']
    bars = ax_t.bar(names, vals, color=palette[:len(names)], edgecolor='white')
    for bar, v in zip(bars, vals):
        ax_t.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.015,
                  f'{v}', ha='center', va='bottom', fontsize=9, color='#333')
    ax_t.set_title('④ Tail Length 分布（聚合后）', fontsize=13, fontweight='bold', pad=10)
    ax_t.set_ylabel('样本数', fontsize=10)
    ax_t.spines['top'].set_visible(False); ax_t.spines['right'].set_visible(False)
    plt.setp(ax_t.get_xticklabels(), rotation=18, ha='right', fontsize=9)

    # ====== Toxicity 直方 ======
    ax_tox = fig.add_subplot(gs[2, 1])
    if tox:
        ax_tox.hist(tox, bins=12, color='#5aa473', edgecolor='white', alpha=0.9)
        ax_tox.axvline(sum(tox) / len(tox), color='#c0392b', linestyle='--',
                       linewidth=1.4, label=f'mean={sum(tox)/len(tox):.3f}')
        ax_tox.legend(fontsize=9, frameon=False)
    ax_tox.set_title(f'⑤ Toxicity 上界分布  (n={len(tox)})', fontsize=13, fontweight='bold', pad=10)
    ax_tox.set_xlabel('toxicity_max', fontsize=10)
    ax_tox.set_ylabel('频次', fontsize=10)
    ax_tox.spines['top'].set_visible(False); ax_tox.spines['right'].set_visible(False)

    # ====== 演进 + 说明 ======
    ax_evo = fig.add_subplot(gs[2, 2])
    ax_evo.axis('off')
    ax_evo.set_xlim(0, 10); ax_evo.set_ylim(0, 10)
    ax_evo.set_title('⑥ 数据演进 & 说明', fontsize=13, fontweight='bold', pad=10, loc='left')

    # 演进时间线
    stages = [(1.0, 80, '阶段一'), (4.5, 160, '阶段二'), (8.5, 500, '当前')]
    ax_evo.plot([s[0] for s in stages], [7.2] * 3, '-', color='#bbb', linewidth=2, zorder=1)
    for x, n, lbl in stages:
        is_cur = (n == 500)
        ax_evo.scatter([x], [7.2], s=520 if is_cur else 360,
                       color='#c0392b' if is_cur else '#3b6db8', zorder=2,
                       edgecolor='white', linewidth=2)
        ax_evo.text(x, 7.2, f'{n}', ha='center', va='center',
                    fontsize=10 if is_cur else 9, fontweight='bold', color='white', zorder=3)
        ax_evo.text(x, 8.4, lbl, ha='center', va='center', fontsize=10, color='#333')

    notes = (
        '· 来源 paper_derived_* 合计占 94%，构成主体\n'
        '· standard_lipid_library 覆盖 MC3 / SM-102 / ALC-0315 等\n'
        '  常用 ionizable lipid，作为参考锚点\n'
        '· Head Group 以 ionizable_amine 为骨架，叠加\n'
        '  imidazole / guanidinium / dendrimer 等多标签\n'
        '· Linker 以 ester / amide / ether 为主流\n'
        '· Tail 集中在 C14 / C16 / C18，并含 branched 设计\n'
        '· toxicity_max 主要分布在 0.05–0.20'
    )
    ax_evo.text(0.2, 5.6, notes, ha='left', va='top', fontsize=9.5, color='#222',
                linespacing=1.55)

    fig.savefig(OUT_PNG, dpi=180, bbox_inches='tight', facecolor='white')
    print(f'[OK] 已保存: {OUT_PNG}')


if __name__ == '__main__':
    main()
