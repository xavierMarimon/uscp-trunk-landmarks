#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figures addicionals i material suplementari.

  fig09  descriptors de l el·lipse per participant  (el resultat inferencial principal)
  fig10  Bland-Altman contra la referencia experta   (estudi d acord de metodes)
  fig11  mapa de calor de la confianca del model     (sosté la limitacio nova)
  fig12  roses d orientacio                          (mostra l estadistica circular)
  figS1  correlograma dels descriptors               (suplementari: redundancia)
  figS2  grafics quantil-quantil                     (suplementari: tria del test)

Us: python src/04_additional_figures.py --tables out_final/tables_final.xlsx
                            --data proj/analisi_regenerada/data --out out_extra
"""
import os
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 18, 16, 14, 14
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'axes.titlesize': FS_TITLE, 'axes.labelsize': FS_LABEL,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEG, 'axes.linewidth': 1.5, 'savefig.dpi': 300,
})
GG2 = ['#F8766D', '#00BFC4']          # USCP, NTD
ORDER = ['C7', 'RSB', 'LSB', 'RPSIS', 'LPSIS']
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def style(ax):
    ax.set_facecolor('lightgrey')
    ax.grid(True, color='white', lw=1, zorder=0)
    ax.tick_params(width=1.5, labelsize=FS_TICK)
    for s in ax.spines.values():
        s.set_edgecolor('black'); s.set_linewidth(1.5)


def save(fig, name, out):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig); log(f'  [figura] {name}')


def sig_label(p, test):
    sym = 't' if 'Welch' in str(test) else 'W'
    txt = 'n.s.' if not np.isfinite(p) or p > 0.05 else (
        '****' if p <= 1e-4 else '***' if p <= 1e-3 else '**' if p <= 1e-2 else '*')
    return txt, sym


# ============================================================== FIGURA 9 =====
def fig_per_participant(tab, out):
    """Cada nen visible. Es la figura del resultat inferencial principal."""
    sh = pd.read_excel(tab, 'table2_per_participant_ellipse')
    sh = sh[~sh.qc_fail]
    res = pd.read_excel(tab, 'table2_group_tests')
    sh['id'] = sh['id'].astype(str).str.zfill(2)
    variables = [('area_ellipse', 'Ellipse area [cm$^2$]', True),
                 ('circularity', 'Circularity $\\mathcal{C}$', False)]
    fig, axes = plt.subplots(len(variables), len(ORDER), figsize=(19, 9))
    for r, (var, lab, logscale) in enumerate(variables):
        for c, mk in enumerate(ORDER):
            ax = axes[r, c]
            d = sh[sh.marker == mk]
            per_child = d.groupby(['id', 'patologic'], as_index=False)[var].median()
            for gi, g in enumerate(['NTD', 'USCP']):
                col = GG2[1] if g == 'NTD' else GG2[0]
                dv = d[d.patologic == g]
                x = np.full(len(dv), gi) + np.random.default_rng(gi).uniform(-.16, .16, len(dv))
                ax.scatter(x, dv[var], s=22, color=col, alpha=.35, zorder=2, linewidths=0)
                pc = per_child[per_child.patologic == g]
                ax.scatter(np.full(len(pc), gi), pc[var], s=95, facecolor='none',
                           edgecolor=col, linewidths=2.2, zorder=4)
                ax.hlines(pc[var].median(), gi - .32, gi + .32, color='k', lw=2.4, zorder=5)
            rr = res[(res.marker == mk) & (res.variable == var)]
            if len(rr):
                rr = rr.iloc[0]
                txt, sym = sig_label(rr.p_FDR, rr.test)
                top = d[var].max()
                yy = top * (1.35 if logscale else 1.06)
                ax.plot([0, 1], [yy, yy], color='k', lw=1.4)
                ax.text(.5, yy, f'{txt} $^{{{sym}}}$', ha='center', va='bottom',
                        fontsize=FS_LEG, color='red' if txt != 'n.s.' else 'black')
            if logscale:
                ax.set_yscale('log')
            # marge superior perque els asteriscs i el superindex no quedin tallats
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 2.0 if logscale else hi + 0.13 * (hi - lo))
            ax.set_xlim(-.55, 1.55); ax.set_xticks([0, 1]); ax.set_xticklabels(['NTD', 'USCP'])
            if r == 0:
                ax.set_title(mk, fontsize=FS_TITLE, pad=26)
            if c == 0:
                ax.set_ylabel(lab, labelpad=8)
            style(ax)
    h = [Line2D([0], [0], marker='o', ls='', color=GG2[1], alpha=.5, ms=7, label='single task'),
         Line2D([0], [0], marker='o', ls='', mfc='none', mec='k', mew=2, ms=11,
                label='participant median'),
         Line2D([0], [0], color='k', lw=2.4, label='group median')]
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False,
               fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.005))
    save(fig, 'fig09_per_participant_descriptors', out)
    log(f'  fig09: {sh.id.nunique()} participants · {len(sh)} el·lipses')


# ============================================================= FIGURA 10 =====
def fig_bland_altman(data_dir, out, test_file='df_test_v2.csv'):
    """Bland-Altman de la magnitud radial contra la referencia experta."""
    df = pd.read_csv(os.path.join(data_dir, test_file))
    cols = [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')]
    df['cut'] = df['cut'].astype(str)
    for v in df.video.unique():
        m = df.video == v
        df.loc[m, cols] = df.loc[m, cols] - df.loc[m, cols].median()
    NAM = {'C7': 'C7', 'AD': 'RSB', 'AI': 'LSB', 'ID': 'RPSIS', 'II': 'LPSIS'}
    for k in NAM:
        df[k] = np.hypot(df[f'{k}_X'], df[f'{k}_Y'])
    df['sticker'] = df['sticker'].replace({'G0': 'Markerless', 'G1': 'Marked'})

    def paired(method):
        rows = []
        for (i, im), g in df[df.sticker == 'Marked'].groupby(['id', 'image']):
            ref = g[(g.cut == 'D') & (g.type == 'kinovea')]
            est = g[g.type == 'dlc'] if method == 'DLC' else g[(g.cut == 'C') & (g.type == 'kinovea')]
            if len(ref) != len(est) or not len(ref):
                continue
            for k, mk in NAM.items():
                rows.append(pd.DataFrame({
                    'marker': mk,
                    'mean': (ref[k].to_numpy() + est[k].to_numpy()) / 2,
                    'diff': est[k].to_numpy() - ref[k].to_numpy()}))
        return pd.concat(rows, ignore_index=True)

    fig, axes = plt.subplots(2, len(ORDER), figsize=(19, 9), sharex='col')
    stats_rows = []
    for r, method in enumerate(['DLC', 'Kinovea']):
        ba = paired(method)
        for c, mk in enumerate(ORDER):
            ax = axes[r, c]
            d = ba[ba.marker == mk]
            bias, sd = d['diff'].mean(), d['diff'].std(ddof=1)
            lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
            ax.scatter(d['mean'], d['diff'], s=4, alpha=.05, color=GG2[r],
                       zorder=2, linewidths=0)
            for y, ls, lw in [(bias, '-', 2.0), (lo, '--', 1.6), (hi, '--', 1.6)]:
                ax.axhline(y, color='k', ls=ls, lw=lw, zorder=4)
            ax.axhline(0, color='0.45', ls=':', lw=1.2, zorder=3)
            rho, pv = stats.spearmanr(d['mean'], np.abs(d['diff']))
            stats_rows.append({'method': method, 'marker': mk, 'n': len(d),
                               'bias_cm': bias, 'sd_cm': sd, 'LoA_low': lo, 'LoA_high': hi,
                               'spearman_absdiff_vs_mean': rho, 'p': pv})
            ax.text(.03, .97, f'bias {bias:+.2f}\nLoA {lo:+.2f} / {hi:+.2f}',
                    transform=ax.transAxes, va='top', ha='left', fontsize=FS_TICK - 1)
            if r == 0:
                ax.set_title(mk, fontsize=FS_TITLE, pad=10)
            if c == 0:
                ax.set_ylabel(f'{method} − reference [cm]', labelpad=8)
            if r == 1:
                ax.set_xlabel('mean of the two [cm]', labelpad=6)
            lim = max(3.0, np.nanpercentile(np.abs(d['diff']), 99.5) * 1.15)
            ax.set_ylim(-lim, lim)
            style(ax)
    fig.text(0.005, 0.97, 'a', fontweight='bold', fontsize=FS_TITLE)
    fig.text(0.005, 0.50, 'b', fontweight='bold', fontsize=FS_TITLE)
    fig.tight_layout()
    save(fig, 'fig10_bland_altman', out)
    t = pd.DataFrame(stats_rows)
    log('\nBland-Altman (biaix i limits d acord):\n' + t.round(3).to_string(index=False))
    return t


# ============================================================= FIGURA 11 =====
def fig_likelihood_heatmap(tab, out):
    lik = pd.read_excel(tab, 'likelihood_diagnostics')
    g1 = lik[lik.sticker == 'G1'].copy()
    USCP = {3, 4, 8, 9, 11, 13, 14}
    g1['idn'] = g1.id.astype(int)
    g1['group'] = np.where(g1.idn.isin(USCP), 'USCP', 'NTD')
    g1['row'] = (g1.group + '  ' + g1.id.astype(str).str.zfill(2)
                 + ' · task ' + g1.task.astype(str))
    piv = g1.pivot_table(index='row', columns='marker', values='likelihood_median')
    piv = piv.reindex(columns=ORDER)
    piv = piv.reindex(sorted(piv.index, key=lambda s: (s.split()[0] != 'NTD', s)))
    fig, ax = plt.subplots(figsize=(9, 15))
    hm = sns.heatmap(piv, cmap='viridis', vmin=0, vmax=1, ax=ax,
                     cbar_kws={'label': 'median DeepLabCut likelihood', 'shrink': .5},
                     linewidths=.6, linecolor='white')
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if np.isfinite(v) and v < 0.6:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                                           edgecolor='red', lw=2.6, zorder=5))
    ax.set_xlabel(''); ax.set_ylabel('')
    ax.set_title('Model confidence, marked condition', fontsize=FS_TITLE, pad=14)
    ax.tick_params(labelsize=FS_TICK - 2)
    fig.tight_layout()
    save(fig, 'fig11_likelihood_heatmap', out)
    n_bad = int((piv < 0.6).sum().sum())
    log(f'  fig11: {n_bad} combinacions per sota de 0.6, totes a '
        f'{piv.columns[(piv < 0.6).sum() > 0].tolist()}')


# ============================================================= FIGURA 12 =====
def fig_orientation_rose(tab, out):
    sh = pd.read_excel(tab, 'table2_per_participant_ellipse')
    sh = sh[~sh.qc_fail]
    res = pd.read_excel(tab, 'table2_group_tests')
    fig, axes = plt.subplots(1, len(ORDER), figsize=(19, 5),
                             subplot_kw={'projection': 'polar'})
    bins = np.linspace(0, np.pi, 19)
    for c, mk in enumerate(ORDER):
        ax = axes[c]
        d = sh[sh.marker == mk]
        for g, col in [('NTD', GG2[1]), ('USCP', GG2[0])]:
            th = d[d.patologic == g]['theta_rad'].to_numpy() % np.pi
            h, _ = np.histogram(th, bins=bins)
            ax.bar(bins[:-1], h, width=np.diff(bins), bottom=0, align='edge',
                   color=col, alpha=.55, edgecolor=col, lw=1.2)
            phi = 2 * th
            C, S = np.cos(phi).mean(), np.sin(phi).mean()
            mean_axis = (0.5 * np.arctan2(S, C)) % np.pi
            ax.annotate('', xy=(mean_axis, h.max() * 1.05), xytext=(mean_axis, 0),
                        arrowprops=dict(arrowstyle='-|>', color=col, lw=2.6,
                                        mutation_scale=16))
        ax.set_thetamin(0); ax.set_thetamax(180)
        ax.set_theta_zero_location('E')
        ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180]))
        ax.set_xticklabels(['0°', '45°', '90°', '135°', '180°'], fontsize=FS_TICK - 2)
        ax.set_yticklabels([])
        rr = res[(res.marker == mk) & (res.variable == 'theta (axial)')]
        sub = f"\nΔ axis {rr.iloc[0]['separacio_eixos_deg']:.1f}°, p = {rr.iloc[0]['p_FDR']:.2f}" if len(rr) else ''
        ax.set_title(mk + sub, fontsize=FS_TICK + 2, pad=16)
        ax.grid(color='white', lw=1)
        ax.set_facecolor('lightgrey')
    h = [Line2D([0], [0], color=GG2[1], lw=6, alpha=.6, label='NTD'),
         Line2D([0], [0], color=GG2[0], lw=6, alpha=.6, label='USCP'),
         Line2D([0], [0], color='k', lw=2.4, label='mean axis')]
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False,
               fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.01))
    save(fig, 'fig12_orientation_rose', out)


# ====================================================== SUPLEMENTARI S1 ======
def fig_correlogram(tab, out):
    sh = pd.read_excel(tab, 'table2_per_participant_ellipse')
    sh = sh[~sh.qc_fail]
    v = ['major_axis', 'minor_axis', 'area_ellipse', 'rho', 'circularity', 'theta_deg']
    names = ['2a', '2b', 'A', 'rho', 'C', 'theta']
    corr = sh[v].corr(method='spearman')
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1,
                xticklabels=names, yticklabels=names, ax=ax, linewidths=.8,
                linecolor='white', annot_kws={'fontsize': FS_TICK},
                cbar_kws={'label': "Spearman's ρ"})
    ax.set_title('Ellipse descriptors are not independent', fontsize=FS_TITLE, pad=12)
    fig.tight_layout()
    save(fig, 'figS1_descriptor_correlogram', out)
    log(f"  figS1: corr(rho, C) = {corr.loc['rho','circularity']:.3f} — "
        f"son practicament el mateix descriptor")


# ====================================================== SUPLEMENTARI S2 ======
def fig_qq(tab, out):
    sh = pd.read_excel(tab, 'table2_per_participant_ellipse')
    sh = sh[~sh.qc_fail]
    v = [('area_ellipse', 'Ellipse area'), ('circularity', 'Circularity'),
         ('major_axis', 'Major axis'), ('rho', 'Axis ratio')]
    fig, axes = plt.subplots(len(v), len(ORDER), figsize=(19, 15))
    for r, (var, lab) in enumerate(v):
        for c, mk in enumerate(ORDER):
            ax = axes[r, c]
            for g, col in [('NTD', GG2[1]), ('USCP', GG2[0])]:
                d = sh[(sh.marker == mk) & (sh.patologic == g)][var].dropna()
                if len(d) < 3:
                    continue
                osm, osr = stats.probplot(d, dist='norm', fit=False)
                ax.scatter(osm, (osr - d.mean()) / d.std(ddof=1), s=18, color=col,
                           alpha=.75, zorder=3, linewidths=0,
                           label=f'{g} (SW p={stats.shapiro(d).pvalue:.3f})')
            lim = 2.6
            ax.plot([-lim, lim], [-lim, lim], color='k', lw=1.2, ls='--', zorder=2)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            if r == 0:
                ax.set_title(mk, fontsize=FS_TITLE, pad=8)
            if c == 0:
                ax.set_ylabel(f'{lab}\nstandardised quantiles', fontsize=FS_TICK)
            if r == len(v) - 1:
                ax.set_xlabel('theoretical quantiles', fontsize=FS_TICK)
            ax.legend(fontsize=9, frameon=False, loc='lower right')
            style(ax); ax.set_box_aspect(1)
    fig.tight_layout()
    save(fig, 'figS2_qq_plots', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_per_participant(a.tables, a.out)
    ba = fig_bland_altman(a.data, a.out)
    fig_likelihood_heatmap(a.tables, a.out)
    fig_orientation_rose(a.tables, a.out)
    fig_correlogram(a.tables, a.out)
    fig_qq(a.tables, a.out)
    with pd.ExcelWriter(os.path.join(a.out, 'tables_extra.xlsx')) as w:
        ba.to_excel(w, sheet_name='bland_altman', index=False)
    open(os.path.join(a.out, 'log_extra.txt'), 'w').write('\n'.join(LOG))
    log('FET')


if __name__ == '__main__':
    main()
