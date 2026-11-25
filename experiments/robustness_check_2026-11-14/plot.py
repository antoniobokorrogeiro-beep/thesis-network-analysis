import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, sys
d = sys.argv[1]
r = pd.read_csv(f'{d}/results_pipe_126.csv')
r['date'] = pd.PeriodIndex(r.quarter, freq='Q').to_timestamp(how='end')
p = r.pivot(index='date', columns='variant', values='ami')
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
series = [('mktresid_tmfg', 'Market-mode removed (one-factor residuals)', '#eb6834', 0.407),
          ('pearson_tmfg', 'Pearson returns (thesis return layer)', '#2a78d6', 0.386),
          ('lwpartial_abs_tmfg', 'Ledoit-Wolf partial (thesis partial layer)', '#1baf7a', 0.063)]
fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200); fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
for a, b in [('2007-12-01', '2009-06-30'), ('2020-02-01', '2020-04-30')]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='#efeeea', lw=0)
for k, lab, c, m in series:
    ax.plot(p.index, p[k], color=c, lw=2, solid_capstyle='round')
ax.plot(p.index, p['shuffled_null_tmfg'], color='#8a8984', lw=1.2, ls=(0, (4, 3)))
x = p.index[-1] + pd.Timedelta(days=60)
ax.text(x, 0.425, 'Market mode removed\nmean 0.41', color=INK, fontsize=9, va='center')
ax.text(x, 0.345, 'Pearson returns\nmean 0.39', color=INK, fontsize=9, va='center')
ax.text(x, 0.066, 'Ledoit-Wolf partial\nmean 0.06', color=INK, fontsize=9, va='center')
ax.text(x, 0.004, 'Shuffled-returns null\nmean 0.00', color=MUTED, fontsize=9, va='center')
for yy, c in [(0.425, '#eb6834'), (0.345, '#2a78d6'), (0.066, '#1baf7a')]:
    ax.plot([p.index[-1] + pd.Timedelta(days=15), p.index[-1] + pd.Timedelta(days=45)], [yy, yy], color=c, lw=2, clip_on=False)
ax.text(pd.Timestamp('2008-09-15'), 0.565, 'GFC', color=MUTED, fontsize=9, ha='center'); ax.text(pd.Timestamp('2020-03-15'), 0.565, 'COVID', color=MUTED, fontsize=9, ha='center')
ax.set_ylim(-0.03, 0.6); ax.set_xlim(p.index[0], p.index[-1] + pd.Timedelta(days=30))
ax.set_ylabel('AMI, Leiden communities vs GICS sectors', color=MUTED, fontsize=9.5)
ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#b9b8b2'); ax.tick_params(colors=MUTED, labelsize=9, length=0)
fig.suptitle('Removing the market mode does not remove the sector signal', x=0.065, y=0.975, ha='left', fontsize=13.5, color=INK, fontweight='bold')
ax.set_title('Community-GICS alignment of quarterly TMFG networks, 126-day window, thesis node set (82 quarters, 2004-2024)', loc='left', fontsize=9.5, color=MUTED, pad=10)
fig.subplots_adjust(left=0.065, right=0.83, top=0.86, bottom=0.08)
fig.savefig(f'{d}/ami_market_mode_check.png', facecolor=fig.get_facecolor())
