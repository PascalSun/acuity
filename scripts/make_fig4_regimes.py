"""Figure: each model traced from its controlled score to its operational score."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype'] = 42

d = json.load(open('results/regimes_clean_final.json'))
SHORT = {'gpt-4.1-2025-04-14': 'GPT-4.1', 'claude-sonnet-4-5-20250929': 'Sonnet',
         'gemini-2.5-flash': 'Flash', 'gpt-4.1-mini': '4.1-mini',
         'gpt-4o-mini': '4o-mini', 'claude-haiku-4-5-20251001': 'Haiku'}

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "text.color": "#282C34",
                     "xtick.color": "#6E747D", "ytick.color": "#6E747D", "axes.edgecolor": "#D6DAE0"})
fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75), dpi=300, sharey=True)

def spread(vals, gap=0.037):
    y = [None] * len(vals); prev = -9
    for i in sorted(range(len(vals)), key=lambda i: vals[i]):
        prev = max(vals[i], prev + gap); y[i] = prev
    return y

for ax, db, title, col in zip(axes, ['wamex', 'acywa'],
                              ['WAMEX (Star)', 'ACYWA (Snowflake)'], ['#2E6FAC', '#B3261E']):
    pts = [(d[db]['controlled'][m], d[db]['operational'][m], lab) for m, lab in SHORT.items()]
    for c, o, _ in pts:
        ax.plot([0, 1], [c, o], color=col, lw=0.9, alpha=.7, zorder=2)
        ax.plot([0, 1], [c, o], 'o', ms=2.2, color=col, zorder=3)
    for (c, o, lab), yr in zip(pts, spread([p[1] for p in pts])):
        ax.text(1.10, yr, lab, ha='left', va='center', fontsize=5.6, color='#282C34')
        if abs(yr - o) > 0.005:
            ax.plot([1.03, 1.08], [o, yr], color='#C9CDD3', lw=0.4, zorder=1)
    lo, hi = min(p[0] for p in pts), max(p[0] for p in pts)
    ax.annotate('', xy=(-0.13, lo), xytext=(-0.13, hi), zorder=2,
                arrowprops=dict(arrowstyle='|-|,widthA=0.22,widthB=0.22', color='#9AA0A8', lw=0.6))
    ax.text(-0.19, (lo + hi) / 2, f'{hi-lo:.2f}', ha='right', va='center', fontsize=5.6, color='#6E747D')
    ax.set_title(title, fontsize=6.8, pad=3, color=col)
    ax.set_xlim(-0.55, 1.95); ax.set_xticks([0, 1])
    ax.set_xticklabels(['controlled', 'operational'], fontsize=6.2)
    for sp in ['top', 'right', 'bottom']: ax.spines[sp].set_visible(False)
    ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', labelsize=6.2, length=2)

axes[0].set_ylabel('row-F1', fontsize=6.8)
axes[0].set_ylim(0.28, 0.93); axes[0].set_yticks([0.3, 0.5, 0.7, 0.9])
plt.tight_layout(pad=0.15, w_pad=0.9)
plt.savefig("figures/fig4_regimes.pdf", bbox_inches="tight", pad_inches=0.02)
print("saved figures/fig4_regimes.pdf")
