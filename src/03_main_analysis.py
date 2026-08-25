#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline d'analisi del manuscrit — VERSIO 2 (criteris corregits).

Diferencies respecte de la v1 (que reproduia el codi original bit a bit):

  1. Contorns de densitat definits per MASSA DE PROBABILITAT (HDR): R50, R86.5, R95.
     Substitueixen els nivells z = mitjana + k*sd, que no eren implementables a -2
     (la densitat es no negativa i mitjana - 2*sd surt negativa a tots els marcadors).
     Com que el nivell es un quantil de la densitat als propis punts, NO depen de la
     graella: els contorns son directament comparables entre panells i entre grups.
  2. Amplada de banda del KDE: regla de Scott (per defecte de gaussian_kde), la
     mateixa per a totes les distribucions comparades. Abans: 0.1 fix, i 0.2 per a
     la referencia experta.
  3. Centrat de les trajectories: MEDIANA temporal a tot arreu (abans, mitjana a
     Paper_1_1).
  4. El·lipse de confianca del 95 %: n_std = sqrt(chi2(2, 0.95)) = 2.4477, coherent
     amb l'equacio (6) del manuscrit. Abans n_std = 2 (86.5 %).
  5. MATEIX estimador d'el·lipse als dos nivells d'agregacio: descomposicio propia de
     la covariancia dels punts retinguts dins R95. Abans la Taula 2 feia servir
     skimage EllipseModel (ajust algebraic de conica, pensat per a punts SOBRE una
     el·lipse, no per a un nuvol ple) i calia un filtre no declarat major_axis > 20.
  6. Orientacio theta tractada com a dada AXIAL: estadistica circular sobre l'angle
     doblat i test de permutacions entre grups.
  7. S'afegeixen RMSE i distancia euclidiana punt a punt al costat del MAE.
  8. Normalitat: Shapiro-Wilk si n <= 5000; per sobre, Anderson-Darling comparat amb
     el seu VALOR CRITIC al 5 % (abans es comparava l'estadistic amb 0.05).
  9. Estil unificat i anotacio de significacio amb superindex del test aplicat.

Us:  python src/03_main_analysis.py --data DATA_DIR --out OUT_DIR --train df_train_full14b.csv
"""
import os
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from matplotlib.patches import Patch, Ellipse
from matplotlib.lines import Line2D
from scipy.stats import (gaussian_kde, shapiro, ttest_ind, mannwhitneyu, norm,
                         anderson, chi2)
import pingouin as pg

warnings.filterwarnings('ignore')

# ------------------------------------------------------------------ estil ---
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 18, 16, 14, 14
plt.rcParams.update({
    'font.family': 'sans-serif',
    # Arial i Helvetica primer; Liberation Sans es metricament compatible amb Arial
    # i serveix de reserva en maquines sense les tipografies de Microsoft.
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
    'axes.titlesize': FS_TITLE, 'axes.labelsize': FS_LABEL,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEG, 'figure.titlesize': FS_TITLE,
    'axes.linewidth': 1.5, 'savefig.dpi': 300, 'figure.dpi': 110,
})

# -------------------------------------------------------------- constants ---
USCP_IDS = {3, 4, 8, 9, 11, 13, 14}
CUSTOM_LABELS = {'C7': 'C7', 'AD': 'RSB', 'AI': 'LSB', 'ID': 'RPSIS', 'II': 'LPSIS'}
MARKER_ADJ = {'C7': (0, 44), 'AD': (15, 36), 'AI': (-15, 36),
              'II': (-5, -11), 'ID': (5, -11)}
COLS_MAG = ['C7', 'AD', 'AI', 'II', 'ID']
X_ORDER = ['C7', 'AD', 'AI', 'ID', 'II']

HDR_MASSES = (0.50, 0.865, 0.95)          # R50, R86.5, R95
# traç discontinu = R50, traç i punt = R86.5, continu = R95
HDR_STYLE = {0.50: ('dashed', 1.4), 0.865: ('dashdot', 1.2), 0.95: ('solid', 1.2)}
HDR_LABEL = {0.50: 'R$_{50}$', 0.865: 'R$_{86.5}$', 0.95: 'R$_{95}$'}

# paleta qualitativa de ggplot2 (hue_pal); per a dos grups, els dos per defecte
GG_PALETTE = ['#F8766D', '#00BFC4', '#7CAE00', '#C77CFF', '#00A9FF', '#CD9600']
GG2 = ['#F8766D', '#00BFC4']
GG_XY = ['#F8766D', '#619CFF']   # paleta per a les series x / y de les trajectories
SPATIAL_CMAP = 'inferno'                  # paleta perceptual per a les figures espacials
SILHOUETTE = None                          # loaded from assets/body_outline_cm.csv
N_STD_95 = float(np.sqrt(chi2.ppf(0.95, 2)))   # 2.4477 -> el·lipse del 95 %

TABLES, LOGLINES = {}, []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOGLINES.append(s)


def save(fig, name, outdir):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(outdir, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)
    log(f'  [figura] {name}')


def square(ax):
    ax.set_box_aspect(1)


def load_silhouette(path='assets/body_outline_cm.csv'):
    """Contorn corporal vectoritzat (referencia anatomica, no una mesura)."""
    global SILHOUETTE
    if SILHOUETTE is None and os.path.exists(path):
        SILHOUETTE = np.loadtxt(path, delimiter=',', skiprows=1)
    return SILHOUETTE


def draw_silhouette(ax, lw=1.5):
    sil = load_silhouette()
    if sil is not None:
        ax.plot(sil[:, 0], sil[:, 1], color='black', lw=lw, zorder=6,
                solid_capstyle='round')


def panel_label(ax, letter):
    ax.set_title(letter, loc='left', fontweight='bold', fontsize=FS_TITLE, pad=10)


def spatial_legend(fig, marker_handles, extra=True):
    """Llegenda comuna sota els panells: marcadors i, opcionalment, el
    significat de cada tipus de linia de contorn."""
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    h = list(marker_handles)
    if extra:
        h = h + hdr_style_handles()
    fig.legend(handles=h, loc='lower center', ncol=len(h), frameon=False,
               fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.005))


def hdr_style_handles():
    return [Line2D([0], [0], color='k', ls=HDR_STYLE[m][0], lw=HDR_STYLE[m][1],
                   label=HDR_LABEL[m]) for m in HDR_MASSES]


def style_axes(ax):
    ax.set_facecolor('lightgrey')
    ax.grid(True, which='major', color='white', linestyle='-', linewidth=1, zorder=0)
    ax.tick_params(width=1.5, pad=5, labelsize=FS_TICK)
    for s in ax.spines.values():
        s.set_edgecolor('black')
        s.set_linewidth(1.5)


# ------------------------------------------------------- densitat i HDR -----
def kde_hdr(x, y, masses=HDR_MASSES, grid_n=160, margin=0.15):
    """KDE amb regla de Scott i regions de densitat mes alta (HDR).

    El nivell de cada contorn es el quantil (1-m) de la densitat avaluada als
    propis punts, de manera que la regio conte aproximadament una fraccio m de
    les observacions. Aixo fa el nivell independent de la graella.
    Retorna (X, Y, Z, levels, inside) on inside[m] es la mascara booleana dels
    punts continguts a la regio de massa m.
    """
    pts = np.vstack([x, y])
    kde = gaussian_kde(pts)                    # bw_method=None -> Scott
    dens = kde(pts)
    levels = {m: float(np.quantile(dens, 1.0 - m)) for m in masses}
    inside = {m: dens >= levels[m] for m in masses}
    dx = (x.max() - x.min()) or 1.0
    dy = (y.max() - y.min()) or 1.0
    gx = np.linspace(x.min() - margin * dx, x.max() + margin * dx, grid_n)
    gy = np.linspace(y.min() - margin * dy, y.max() + margin * dy, grid_n)
    X, Y = np.meshgrid(gx, gy)
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    return X, Y, Z, levels, inside


KDE_MAX_POINTS = 6000      # tope de punts per a l estimacio de densitat


def subsample(x, y, seed=0, nmax=KDE_MAX_POINTS):
    """Submostra aleatoria reproduible. Amb milers de punts, l estimacio de la
    densitat i de la covariancia son indistingibles de les que dona la mostra
    completa, i el cost computacional baixa dos ordres de magnitud."""
    n = x.size
    if n <= nmax:
        return x, y
    idx = np.random.default_rng(seed).choice(n, nmax, replace=False)
    idx.sort()
    return x[idx], y[idx]


def shoelace(seg):
    xx, yy = seg[:, 0], seg[:, 1]
    per = float(np.sum(np.hypot(np.diff(xx), np.diff(yy))))
    area = float(0.5 * np.abs(np.dot(xx, np.roll(yy, 1)) - np.dot(yy, np.roll(xx, 1))))
    return per, area


def contour_metrics(cs):
    """Perimetre i area del segment mes gran del contorn."""
    segs = [p.vertices for p in cs.get_paths()]
    if not segs:
        return np.nan, np.nan
    return shoelace(max(segs, key=lambda s: s.shape[0]))


# ----------------------------------------------------------- el·lipses ------
def cov_ellipse(x, y, n_std=N_STD_95):
    """El·lipse de confianca a partir de la covariancia.
    Retorna (2a, 2b, theta_rad, centre, cov). theta es l'angle del vector propi
    dominant respecte de l'horitzontal, sense plegar (dada axial, modul pi)."""
    pts = np.column_stack([x, y])
    c = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    o = vals.argsort()[::-1]
    vals, vecs = vals[o], vecs[:, o]
    vals = np.clip(vals, 0, None)
    major, minor = 2 * n_std * np.sqrt(vals)
    theta = np.arctan2(vecs[1, 0], vecs[0, 0]) % np.pi
    return float(major), float(minor), float(theta), c, cov


def ellipse_perimeter(major, minor):
    """Perimetre per la PRIMERA aproximacio de Ramanujan."""
    a, b = major / 2, minor / 2
    return float(np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))))


def ellipse_area(major, minor):
    return float(np.pi * (major / 2) * (minor / 2))


def circularity(perimeter, area):
    return float(4 * np.pi * area / perimeter ** 2) if perimeter else np.nan


def draw_ellipse(ax, major, minor, theta, centre, **kw):
    e = Ellipse(xy=centre, width=major, height=minor,
                angle=np.degrees(theta), facecolor='none', **kw)
    ax.add_patch(e)
    return e


# ------------------------------------------------- estadistica circular -----
def circ_axial_summary(theta_rad):
    """Resum d'una mostra de dades AXIALS (modul pi) per l'angle doblat."""
    t = np.asarray(theta_rad, float)
    phi = 2 * t
    C, S = np.mean(np.cos(phi)), np.mean(np.sin(phi))
    R = float(np.hypot(C, S))
    mean_axis = (0.5 * np.arctan2(S, C)) % np.pi
    disp = float(np.sqrt(-2 * np.log(R)) / 2) if R > 0 else np.nan  # rad, escala axial
    return {'mean_axis_rad': float(mean_axis),
            'mean_axis_deg': float(np.degrees(mean_axis)),
            'R': R, 'circ_sd_rad': disp, 'circ_sd_deg': float(np.degrees(disp)),
            'n': int(t.size)}


def circ_axial_permtest(a, b, n_perm=10000, seed=0):
    """Test de permutacions per a la diferencia entre eixos mitjans (dades axials)."""
    a, b = np.asarray(a, float), np.asarray(b, float)

    def sep(x, y):
        pa = circ_axial_summary(x)['mean_axis_rad']
        pb = circ_axial_summary(y)['mean_axis_rad']
        d = abs(pa - pb) % np.pi
        return min(d, np.pi - d)

    obs = sep(a, b)
    pool = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        if sep(p[:na], p[na:]) >= obs - 1e-12:
            cnt += 1
    return float(np.degrees(obs)), (cnt + 1) / (n_perm + 1)


# ------------------------------------------------------- tests i figures ----
def is_normal(data, alpha=0.05):
    """Shapiro-Wilk fins a 5000 mostres; per sobre, Anderson-Darling contra el seu
    valor critic al 5 % (no contra 0.05, que era l'error del codi original)."""
    d = np.asarray(data, float)
    d = d[np.isfinite(d)]
    if d.size < 3:
        return False
    if d.size <= 5000:
        return shapiro(d).pvalue > alpha
    r = anderson(d)
    crit = r.critical_values[list(r.significance_level).index(15.0)] \
        if 15.0 in list(r.significance_level) else r.critical_values[2]
    idx = int(np.argmin(np.abs(np.array(r.significance_level) - 5.0)))
    crit = r.critical_values[idx]
    return r.statistic < crit


def choose_test(a, b):
    """Retorna (p, etiqueta del test, simbol de superindex)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, 'cap', ''
    if is_normal(a) and is_normal(b):
        _, p = ttest_ind(a, b, equal_var=False)
        return float(p), "Welch t", 't'
    _, p = mannwhitneyu(a, b, alternative='two-sided')
    return float(p), 'Mann-Whitney', 'W'


def stars(p):
    if not np.isfinite(p):
        return ''
    if p <= 0.0001: return '****'
    if p <= 0.001:  return '***'
    if p <= 0.01:   return '**'
    if p <= 0.05:   return '*'
    return 'n.s.'


def annotate_bars(ax, data, x, y, hue, x_order, hue_order=None, quantile=0.85,
                  y_agg=0.05, y_mult=None, log_prefix=''):
    """Compara els dos grups de cada categoria, dibuixa la barra de significacio i
    hi posa els asteriscs (o n.s.) amb el superindex del test aplicat."""
    hue_order = hue_order or list(pd.unique(data[hue]))
    g1, g2 = hue_order[0], hue_order[1]
    rows = []
    for i, col in enumerate(x_order):
        a = data[(data[x] == col) & (data[hue] == g1)][y].dropna()
        b = data[(data[x] == col) & (data[hue] == g2)][y].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        p, test, sym = choose_test(a, b)
        rows.append({'category': col, f'n_{g1}': len(a), f'n_{g2}': len(b),
                     f'{g1}_median': float(np.median(a)), f'{g2}_median': float(np.median(b)),
                     'test': test, 'p_value': p, 'significant': p <= 0.05})
        log(f'{log_prefix}    {CUSTOM_LABELS.get(col, col)}: {test}, p = {p:.4g}')

        def whisker_top(s):
            q1, q3 = s.quantile(.25), s.quantile(.75)
            return float(s[s <= q3 + 1.5 * (q3 - q1)].max())

        top = max(whisker_top(a), whisker_top(b))
        if y_mult:                    # eixos logaritmics: desplacament multiplicatiu
            ypos = max(top, 1e-3) * y_mult
            tick = ypos * (1 - 1 / y_mult ** 0.35)
        else:
            ypos = top + y_agg
            tick = y_agg * 0.45      # brida curta, no fins al quartil
        xp = (i - 0.2, i + 0.2)
        ax.plot(xp, [ypos, ypos], color='k', lw=1.5, zorder=4)
        ax.plot([xp[0], xp[0]], [ypos - tick, ypos], color='k', lw=1.5, zorder=4)
        ax.plot([xp[1], xp[1]], [ypos - tick, ypos], color='k', lw=1.5, zorder=4)
        txt = stars(p)
        col_txt = 'red' if txt not in ('n.s.', '') else 'black'
        size = 24 if txt not in ('n.s.', '') else 14
        ylab = ypos * 1.04 if y_mult else ypos + y_agg * 0.25
        ax.text(i, ylab, txt, color=col_txt, ha='center',
                va='bottom', fontsize=size, zorder=4)
        # superindex amb el test aplicat, just despres dels asteriscs
        ax.text(i, ylab, ' ' * (len(txt) + 1) + f'$^{{{sym}}}$',
                color=col_txt, ha='left', va='bottom', fontsize=FS_TICK, zorder=4)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- helpers ---
def get_mean_positions(data, col_prefix='C7'):
    x_mean = data[f'{col_prefix}_X'].median()
    y_C7 = data[f'{col_prefix}_Y'].median()
    y_I = np.mean([data['ID_Y'].median(), data['II_Y'].median()])
    return x_mean, (y_C7 - y_I) / 4 + y_I


def apply_marker_adjustments(x, y, marker, adj=MARKER_ADJ):
    if marker in adj:
        dx, dy = adj[marker]
        return x + dx, y + dy
    return x, y


def center_by_video_median(df, cols_xy):
    """Centrat de cada trajectoria sobre la seva MEDIANA temporal (eq. 3)."""
    for video in df['video'].unique():
        m = df['video'] == video
        df.loc[m, cols_xy] = df.loc[m, cols_xy] - df.loc[m, cols_xy].median()
    for c in cols_xy:
        if c.endswith('_X'):
            cy = c.replace('_X', '_Y')
            if cy in df.columns:
                df[c.replace('_X', '')] = np.sqrt(df[c] ** 2 + df[cy] ** 2)
    return df


def descriptive(df, binary_var, columns, confidence=0.95):
    out = {}
    g0, g1 = pd.unique(df[binary_var])[:2]
    for col in columns:
        d0 = df[df[binary_var] == g0][col].dropna()
        d1 = df[df[binary_var] == g1][col].dropna()
        p, test, _ = choose_test(d0, d1)
        z = norm.ppf((1 + confidence) / 2)
        sem0 = d0.std(ddof=1) / np.sqrt(len(d0))
        sem1 = d1.std(ddof=1) / np.sqrt(len(d1))
        out[CUSTOM_LABELS.get(col, col)] = {
            f'n {g0}': len(d0), f'n {g1}': len(d1),
            f'{g0} mean+-SEM': f'{d0.mean():.2f} ± {sem0:.2f}',
            f'{g1} mean+-SEM': f'{d1.mean():.2f} ± {sem1:.2f}',
            f'{g0} mean 95%CI': f'{d0.mean():.2f} ({d0.mean()-z*sem0:.2f} – {d0.mean()+z*sem0:.2f})',
            f'{g1} mean 95%CI': f'{d1.mean():.2f} ({d1.mean()-z*sem1:.2f} – {d1.mean()+z*sem1:.2f})',
            f'{g0} median (Q1–Q3)': f'{d0.median():.2f} ({d0.quantile(.25):.2f} – {d0.quantile(.75):.2f})',
            f'{g1} median (Q1–Q3)': f'{d1.median():.2f} ({d1.quantile(.25):.2f} – {d1.quantile(.75):.2f})',
            'test': test, 'p_value': p,
        }
    return pd.DataFrame(out).T


# ======================================================== FIGURA 2 (esquema) =
def figure2(outdir, table1=None):
    """Esquema de l'el·lipse de confianca del 95 % i corba de circularitat."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- (a) geometria
    ax = axes[0]
    rng = np.random.default_rng(3)
    cov = np.array([[9.0, 4.0], [4.0, 3.0]])
    pts = rng.multivariate_normal([0, 0], cov, 1200)
    major, minor, theta, c, _ = cov_ellipse(pts[:, 0], pts[:, 1], N_STD_95)
    a, b = major / 2, minor / 2
    lim = 1.25 * a
    # eix horitzontal de referencia, dibuixat i etiquetat
    ax.axhline(c[1], color='0.35', ls='--', lw=1.2, zorder=2)
    ax.text(c[0] + 0.60 * lim, c[1] - 0.09 * lim, 'horizontal reference',
            ha='center', va='top', fontsize=FS_TICK - 1, color='0.35', zorder=6)
    ax.scatter(pts[:, 0], pts[:, 1], s=7, alpha=0.16, color='#4C72B0',
               zorder=1, linewidths=0)
    draw_ellipse(ax, major, minor, theta, c, edgecolor='black', lw=2.4, zorder=4)
    v1 = np.array([np.cos(theta), np.sin(theta)])
    v2 = np.array([-np.sin(theta), np.cos(theta)])
    ax.annotate('', xy=c + a * v1, xytext=c,
                arrowprops=dict(arrowstyle='-|>', color=GG2[0], lw=2.4,
                                mutation_scale=18), zorder=5)
    ax.annotate('', xy=c + b * v2, xytext=c,
                arrowprops=dict(arrowstyle='-|>', color='#00A35C', lw=2.4,
                                mutation_scale=18), zorder=5)
    # etiquetes dels semieixos, desplacades perpendicularment per no tapar res
    ax.text(*(c + 0.50 * a * v1 + 0.13 * lim * v2), r'$a$', color=GG2[0],
            fontsize=FS_LABEL, ha='center', va='center', zorder=6)
    ax.text(*(c + 0.55 * b * v2 - 0.13 * lim * v1), r'$b$', color='#00A35C',
            fontsize=FS_LABEL, ha='center', va='center', zorder=6)
    ax.text(*(c + 1.10 * a * v1), r'$\mathbf{v}_1$', color=GG2[0],
            fontsize=FS_TICK, ha='center', va='center', zorder=6)
    ax.text(*(c + 1.35 * b * v2), r'$\mathbf{v}_2$', color='#00A35C',
            fontsize=FS_TICK, ha='center', va='center', zorder=6)
    ax.plot(*c, 'ko', ms=8, zorder=6)
    ax.text(c[0] - 0.06 * lim, c[1] - 0.10 * lim, r'$\mathbf{m}$',
            fontsize=FS_LABEL, ha='right', va='top', zorder=6)
    # arc de l angle theta, entre l horitzontal i v1
    arc = np.linspace(0, theta, 80)
    r_arc = 0.30 * a
    ax.plot(c[0] + r_arc * np.cos(arc), c[1] + r_arc * np.sin(arc),
            color='black', lw=1.8, zorder=6)
    ax.text(c[0] + 0.40 * a * np.cos(theta / 2),
            c[1] + 0.40 * a * np.sin(theta / 2), r'$\theta$',
            fontsize=FS_LABEL, ha='center', va='center', zorder=6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('x'); ax.set_ylabel('y')
    panel_label(ax, 'a')
    style_axes(ax); square(ax)

    # --- (b) circularitat contra ratio d'eixos
    ax = axes[1]
    rho = np.linspace(0.02, 1.0, 500)
    A = np.pi * rho                       # amb a = 1
    P = np.pi * (3 * (1 + rho) - np.sqrt((3 + rho) * (1 + 3 * rho)))
    C = 4 * np.pi * A / P ** 2
    ax.plot(rho, C, color=GG2[1], lw=2.6, label=r'circularity $\mathcal{C}$')
    ax.plot(rho, rho, color='0.45', lw=2.0, ls='--', label=r'axis ratio $\rho$')
    if table1 is not None and len(table1):
        sc = table1[table1.marker.isin(['RSB', 'LSB'])]
        if len(sc):
            lo = sc.loc[sc.circularity_ellipse.idxmin()]
            hi = sc.loc[sc.circularity_ellipse.idxmax()]
            for r_, lab in [(lo, f"{lo['label']} {lo['marker']}"), (hi, f"{hi['label']} {hi['marker']}")]:
                ax.plot(r_['rho'], r_['circularity_ellipse'], 'o', ms=11,
                        color=GG2[0], zorder=5)
                ax.annotate(lab, (r_['rho'], r_['circularity_ellipse']),
                            textcoords='offset points', xytext=(10, -16),
                            fontsize=FS_TICK, color=GG2[0])
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r'axis ratio  $\rho = b/a$')
    ax.set_ylabel(r'circularity  $\mathcal{C} = 4\pi A / P^{2}$')
    panel_label(ax, 'b')
    ax.legend(frameon=False, loc='upper left', fontsize=FS_LEG)
    style_axes(ax); square(ax)

    fig.tight_layout()
    save(fig, 'fig02_ellipse_schematic', outdir)


# ================================================ nucli: donut / HDR plot ====
def hdr_panel(ax, groups, cols_mag, title, reference=None, collect=None,
              label=None, draw_ellipses=True, exclude=None):
    """Dibuixa un panell de nuvols amb els contorns HDR i l'el·lipse del 95 %.

    groups: DataFrame ja filtrat (les dades del panell).
    reference: DataFrame opcional (anotacio experta) que es dibuixa en negre.
    """
    cmap = plt.get_cmap(SPATIAL_CMAP)
    legend = []
    xm, ym = get_mean_positions(groups)
    if reference is not None and len(reference):
        xr, yr = get_mean_positions(reference)
    for i, m in enumerate(cols_mag):
        color = cmap(i / len(cols_mag))
        sub_m = groups
        if exclude and m in exclude and 'video' in groups.columns:
            sub_m = groups[~groups['video'].isin(exclude[m])]
        x = (sub_m[f'{m}_X'] - xm).to_numpy()
        y = (sub_m[f'{m}_Y'] - ym).to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if x.size < 20:
            continue
        x, y = apply_marker_adjustments(x, y, m)
        ax.scatter(x, y, s=6, alpha=0.02, color=color, zorder=1, linewidths=0)
        n_tot = x.size
        xs, ys = subsample(x, y, seed=i)
        X, Y, Z, lv, inside = kde_hdr(xs, ys)
        for mass in HDR_MASSES:
            ls, lw = HDR_STYLE[mass]
            cs = ax.contour(X, Y, Z, levels=[lv[mass]], colors=[color],
                            linestyles=ls, linewidths=lw, zorder=3)
            if mass == 0.95 and collect is not None:
                per, area = contour_metrics(cs)
        keep = inside[0.95]
        major, minor, theta, c, _ = cov_ellipse(xs[keep], ys[keep], N_STD_95)
        if draw_ellipses:
            draw_ellipse(ax, major, minor, theta, c, edgecolor='black',
                         ls='--', lw=1.8, zorder=4)
        if collect is not None:
            pe = ellipse_perimeter(major, minor)
            ae = ellipse_area(major, minor)
            collect.append({
                'label': label, 'marker': CUSTOM_LABELS.get(m, m),
                'n_points': int(n_tot), 'n_kde_used': int(xs.size),
                'n_inside_R95': int(keep.sum()),
                'major_axis': major, 'minor_axis': minor,
                'rho': minor / major if major else np.nan,
                'area_ellipse': ae, 'perimeter_ellipse': pe,
                'theta_rad': theta, 'theta_deg': float(np.degrees(theta)),
                'circularity_ellipse': circularity(pe, ae),
                'perimeter_R95': per, 'area_R95': area,
                'circularity_R95': circularity(per, area),
            })
        legend.append(Patch(color=color, label=CUSTOM_LABELS.get(m, m)))
    if reference is not None and len(reference):
        for i, m in enumerate(cols_mag):
            xg = (reference[f'{m}_X'] - xr).to_numpy()
            yg = (reference[f'{m}_Y'] - yr).to_numpy()
            ok = np.isfinite(xg) & np.isfinite(yg)
            xg, yg = xg[ok], yg[ok]
            if xg.size < 20:
                continue
            xg, yg = apply_marker_adjustments(xg, yg, m)
            xg, yg = subsample(xg, yg, seed=100 + i)
            Xg, Yg, Zg, lvg, _ = kde_hdr(xg, yg)
            ax.contour(Xg, Yg, Zg, levels=[lvg[0.95]], colors='black',
                       linewidths=1.6, zorder=5)
    draw_silhouette(ax)
    ax.set_xlabel('X coordinates [cm]', labelpad=10)
    ax.set_ylabel('Y coordinates [cm]', labelpad=10)
    ax.text(0.5, 1.005, title, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=FS_TITLE)
    style_axes(ax); square(ax)
    return legend


def likelihood_table(raw_dir):
    """Confianca del model (likelihood de DLC) per video i marcador.

    El pipeline original descartava aquesta columna. Es el senyal de qualitat
    natural del model i diagnostica directament els fracassos de seguiment."""
    import glob
    rows = []
    pats = ['n train FET', 'n train G0G1', 'n test G0', 'n test G1']
    for sub in pats:
        for f in glob.glob(os.path.join(raw_dir, sub, '*10000.csv')):
            d = pd.read_csv(f)
            base = d.iloc[0, 3:].values
            d.columns = ['t'] + [f'{n}_{c}' for n in base[::3]
                                 for c in ('X', 'Y', 'lik')]
            d = d.drop([0, 1]).reset_index(drop=True).astype(float)
            pid, task, st = os.path.basename(f).split('_')[:3]
            for m in COLS_MAG:
                if f'{m}_lik' not in d.columns:
                    continue
                l = d[f'{m}_lik']
                rows.append({'id': pid, 'task': task, 'sticker': st,
                             'marker': CUSTOM_LABELS.get(m, m), 'n_frames': len(d),
                             'likelihood_median': float(l.median()),
                             'frac_below_0.6': float((l < 0.6).mean())})
    t = pd.DataFrame(rows)
    if len(t):
        t['video'] = ('dlc_' + t.id + '_' + t.task + '_' + t.sticker + '_0')
    return t


# ============================================ PART A: cohort de validacio ====
def part_a(data_dir, out, test_file='df_test_v2.csv'):
    log('\n===== PART A — agreement (participants exclosos de l entrenament) =====')
    df = pd.read_csv(os.path.join(data_dir, test_file))
    cols_xy = [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')]
    df['id'] = df['id'].astype(str).str.zfill(2)
    df['image'] = df['image'].astype(str)
    df['cut'] = df['cut'].astype(str)
    log(f'  files {len(df)} · participants {sorted(df.id.unique())}')
    df = center_by_video_median(df, cols_xy)          # eq. (3): mediana
    df['sticker'] = df['sticker'].replace({'G0': 'Markerless', 'G1': 'Marked'})
    df['type'] = df['type'].replace({'dlc': 'DLC', 'kinovea': 'Kinovea'})

    # ---------------------------------------------------------- Figura 3 ----
    log('\n-- Fig. 3 · trajectories centrades contra la referencia')
    ex_id = sorted(df.id.unique())[-1]
    ex_img = sorted(df[df.id == ex_id].image.unique())[1]
    fig, axes = plt.subplots(len(COLS_MAG), 2, figsize=(14, 11), sharex=True)
    for col, sticker in enumerate(['Markerless', 'Marked']):
        base = (df.id == ex_id) & (df.image == ex_img) & (df.sticker == sticker)
        f_gt = df[base & (df.cut == 'D') & (df.type == 'Kinovea')]
        f_dlc = df[base & (df.type == 'DLC')]
        f_kin = df[base & (df.cut == 'C') & (df.type == 'Kinovea')]
        for i, grp in enumerate(COLS_MAG):
            ax = axes[i, col]
            for j, c in enumerate([f'{grp}_X', f'{grp}_Y']):
                color = GG_XY[j]
                ax.plot(f_dlc['time'], f_dlc[c], ls=':', color=color, lw=2.8)
                ax.plot(f_kin['time'], f_kin[c], ls='dashed', color=color, lw=2.4)
                ax.plot(f_gt['time'], f_gt[c], color=color, lw=3.2)
                if len(f_gt):
                    ax.text(f_gt['time'].iloc[-1], f_gt[c].iloc[-1],
                            ' x' if c.endswith('_X') else ' y', color=color,
                            fontsize=FS_TICK, va='center', ha='left')
            if col == 0:
                ax.set_ylabel(f'{CUSTOM_LABELS[grp]} [cm]', fontsize=FS_LABEL, labelpad=8)
            ax.set_ylim([-15, 15])
            style_axes(ax)
            if i == 0:
                ax.text(0.5, 1.06, sticker, transform=ax.transAxes, ha='center',
                        va='bottom', fontsize=FS_TITLE)
                panel_label(ax, 'ab'[col])
    for ax in axes[-1]:
        ax.set_xlabel('Time [s]', fontsize=FS_LABEL, labelpad=8)
    handles = [Line2D([0], [0], color='k', ls='-', lw=3.2, label='Expert reference'),
               Line2D([0], [0], color='k', ls=':', lw=2.8, label='DeepLabCut'),
               Line2D([0], [0], color='k', ls='dashed', lw=2.4, label='Kinovea'),
               Line2D([0], [0], color=GG_XY[0], lw=4, label='x coordinate'),
               Line2D([0], [0], color=GG_XY[1], lw=4, label='y coordinate')]
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
               fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.0))
    save(fig, f'fig03_trajectories_id{ex_id}_task{ex_img}', out)

    # ---------------------------------------------------------- Figura 4 ----
    log('\n-- Fig. 4 · distribucio espacial DLC vs Kinovea (referencia en negre)')
    coll = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    gt = df[(df.type == 'Kinovea') & (df.cut == 'D') & (df.sticker == 'Marked')]
    for ax, lab in zip(axes, ['DLC', 'Kinovea']):
        sub = df[(df.type == lab) & (df.cut != 'D') & (df.sticker == 'Marked')]
        leg = hdr_panel(ax, sub, COLS_MAG, lab, reference=gt, collect=coll, label=lab)
        ax.set_xlim(-60, 60); ax.set_ylim(-30, 90)
        panel_label(ax, 'ab'[list(axes).index(ax)])
    spatial_legend(fig, leg)
    save(fig, 'fig04_spatial_DLC_vs_Kinovea', out)
    TABLES['fig04_spatial_metrics'] = pd.DataFrame(coll)

    coll = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, lab in zip(axes, ['Markerless', 'Marked']):
        sub = df[(df.type == 'DLC') & (df.cut != 'D') & (df.sticker == lab)]
        ref = df[(df.type == 'Kinovea') & (df.cut == 'D') & (df.sticker == lab)]
        leg = hdr_panel(ax, sub, COLS_MAG, lab, reference=ref, collect=coll, label=lab)
        ax.set_xlim(-60, 60); ax.set_ylim(-30, 90)
        panel_label(ax, 'ab'[list(axes).index(ax)])
    spatial_legend(fig, leg)
    save(fig, 'fig04b_spatial_marked_vs_markerless_test', out)
    TABLES['fig04b_spatial_metrics'] = pd.DataFrame(coll)

    # ------------------------------------------------- metriques d'error ----
    def error_metrics(gt_, pr_):
        out_ = {}
        for c in COLS_MAG:
            e = (pr_[c].to_numpy() - gt_[c].to_numpy())
            out_[c] = {'mae': float(np.mean(np.abs(e))),
                       'rmse': float(np.sqrt(np.mean(e ** 2)))}
            d = np.hypot(pr_[f'{c}_X'].to_numpy() - gt_[f'{c}_X'].to_numpy(),
                         pr_[f'{c}_Y'].to_numpy() - gt_[f'{c}_Y'].to_numpy())
            out_[c]['euclid'] = float(np.mean(d))
        return out_

    log('\n-- Hipotesi 1 · marcadors si / no (DLC contra la referencia)')
    rows = []
    for (i, im, st), g in df.groupby(['id', 'image', 'sticker']):
        gt_ = g[g['cut'] == 'D']
        dl = g[g['type'] == 'DLC']
        if len(gt_) == len(dl) and len(gt_):
            for c, v in error_metrics(gt_, dl).items():
                rows.append({'id': i, 'image': im, 'sticker': st, 'column': c, **v})
    mae1 = pd.DataFrame(rows)
    TABLES['errors_sticker_per_video'] = mae1
    summ1 = mae1.groupby(['column', 'sticker'])[['mae', 'rmse', 'euclid']].median().round(3)
    log(summ1.to_string())
    TABLES['errors_sticker_median'] = summ1.reset_index()

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(data=mae1, x='column', y='mae', hue='sticker', linewidth=1.8, ax=ax,
                palette=GG2, hue_order=['Marked', 'Markerless'],
                order=X_ORDER, showfliers=True)
    style_axes(ax)
    ax.set_xlabel(''); ax.set_ylabel('MAE [cm]', labelpad=10)
    ax.set_xticks(range(len(X_ORDER)))
    ax.set_xticklabels([CUSTOM_LABELS[l] for l in X_ORDER])
    ax.set_ylim([-0.05, 1.75])
    ax.legend(frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0.0, 1.10))
    TABLES['stats_fig07_sticker'] = annotate_bars(
        ax, mae1, 'column', 'mae', 'sticker', X_ORDER,
        hue_order=['Marked', 'Markerless'], quantile=0.85, y_agg=0.05)
    fig.tight_layout()
    save(fig, 'fig07_error_marked_vs_markerless', out)

    log('\n-- Hipotesi 2 · DLC contra Kinovea (nomes marcat)')
    fdf = df[df['sticker'] == 'Marked']
    rows = []
    for (i, im, cu), g in fdf.groupby(['id', 'image', 'cut']):
        gt_ = fdf[(fdf['cut'] == 'D') & (fdf['id'] == i) & (fdf['image'] == im)]
        if len(gt_) == len(g) and cu != 'D' and len(gt_):
            for c, v in error_metrics(gt_, g).items():
                rows.append({'id': i, 'image': im,
                             'method': 'DLC' if cu == '0' else 'Kinovea',
                             'column': c, **v})
    mae2 = pd.DataFrame(rows)
    TABLES['errors_method_per_video'] = mae2
    summ2 = mae2.groupby(['column', 'method'])[['mae', 'rmse', 'euclid']].median().round(3)
    log(summ2.to_string())
    TABLES['errors_method_median'] = summ2.reset_index()
    iqr = mae2.groupby(['column', 'method'])['mae'].agg(
        lambda s: s.quantile(.75) - s.quantile(.25)).round(3)
    log('\n  IQR del MAE:\n' + iqr.to_string())

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(data=mae2, x='column', y='mae', hue='method', linewidth=1.8, ax=ax,
                palette=GG2, hue_order=['DLC', 'Kinovea'],
                order=X_ORDER, showfliers=True)
    style_axes(ax)
    ax.set_xlabel(''); ax.set_ylabel('MAE [cm]', labelpad=10)
    ax.set_xticks(range(len(X_ORDER)))
    ax.set_xticklabels([CUSTOM_LABELS[l] for l in X_ORDER])
    # escala simlog: lineal fins a 0.5 cm i logaritmica per sobre, de manera que
    # les caixes del DLC no quedin aixafades contra l eix
    ax.set_yscale('symlog', linthresh=0.5, linscale=0.9)
    ax.set_ylim([0, 60])
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
        [0, 0.25, 0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, p: f'{v:g}'))
    ax.legend(frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0.0, 1.10))
    TABLES['stats_fig05_method'] = annotate_bars(
        ax, mae2, 'column', 'mae', 'method', X_ORDER,
        hue_order=['DLC', 'Kinovea'], quantile=0.80, y_mult=2.2)
    fig.tight_layout()
    save(fig, 'fig05_error_DLC_vs_Kinovea', out)



def per_video_ellipses(df):
    """El·lipse del 95 % per video i marcador (condicio marcada)."""
    log('\n-- TAULA 2 · el·lipse del 95 % per participant, tasca i marcador')
    dfc = df[(df.sticker == 'Marked') & (df.cut != 'D')]
    rows = []
    for m in COLS_MAG:
        for vid, sub in dfc.groupby('video'):
            x = sub[f'{m}_X'].to_numpy(); y = sub[f'{m}_Y'].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            if x.size < 30:
                continue
            xs, ys = subsample(x, y, seed=7)
            _, _, _, _, inside = kde_hdr(xs, ys)
            keep = inside[0.95]
            major, minor, theta, c, _ = cov_ellipse(xs[keep], ys[keep], N_STD_95)
            pe, ae = ellipse_perimeter(major, minor), ellipse_area(major, minor)
            rows.append({'video': vid, 'id': sub['id'].iloc[0], 'task': sub['image'].iloc[0],
                         'marker': CUSTOM_LABELS.get(m, m), 'patologic': sub['patologic'].iloc[0],
                         'n_points': int(x.size), 'n_kde_used': int(xs.size),
                         'n_inside_R95': int(keep.sum()),
                         'centre_x': float(c[0]), 'centre_y': float(c[1]),
                         'major_axis': major, 'minor_axis': minor,
                         'rho': minor / major if major else np.nan,
                         'area_ellipse': ae, 'theta_rad': theta,
                         'theta_deg': float(np.degrees(theta)),
                         'circularity': circularity(pe, ae)})
    return pd.DataFrame(rows)


# =========================================== PART B: cohort completa (14) ====
def part_b(data_dir, out, train_file):
    log(f'\n===== PART B — organitzacio espacial ({train_file}) =====')
    df = pd.read_csv(os.path.join(data_dir, train_file))
    cols_xy = [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')]
    df['id'] = df['id'].astype(str).str.zfill(2)
    df['image'] = df['image'].astype(str)
    df['cut'] = df['cut'].astype(str)
    df = center_by_video_median(df, cols_xy)
    df['sticker'] = df['sticker'].replace({'G0': 'Markerless', 'G1': 'Marked'})
    df['type'] = df['type'].replace({'dlc': 'DLC'})
    df['patologic'] = df['id'].astype(int).apply(lambda v: 'USCP' if v in USCP_IDS else 'NTD')
    ids = sorted(df.id.unique())
    uscp = [i for i in ids if int(i) in USCP_IDS]
    ntd = [i for i in ids if i not in uscp]
    log(f'  participants n = {len(ids)} · USCP {uscp} (n={len(uscp)}) · NTD {ntd} (n={len(ntd)})')
    log(f'  videos {df.video.nunique()} · files {len(df)}')

    # ------------------------------------ Taula 2 + control de qualitat -----
    shape = per_video_ellipses(df)
    q = shape.groupby('marker')['major_axis'].agg(
        lambda s: s.quantile(.75) + 3 * (s.quantile(.75) - s.quantile(.25)))
    shape['qc_fence_cm'] = shape.marker.map(q)
    shape['qc_geom_fail'] = shape.major_axis > shape.qc_fence_cm
    lik = TABLES.get('likelihood_diagnostics')
    if lik is not None and len(lik):
        lm = lik[lik.sticker == 'G1'].set_index(['video', 'marker'])['likelihood_median']
        shape['likelihood_median'] = [
            lm.get((v, m), np.nan) for v, m in zip(shape.video, shape.marker)]
        shape['qc_lik_fail'] = shape.likelihood_median < 0.6
    else:
        shape['likelihood_median'] = np.nan
        shape['qc_lik_fail'] = False
    shape['qc_fail'] = shape.qc_geom_fail | shape.qc_lik_fail
    bad = shape[shape.qc_fail]
    log('\n-- Control de qualitat --')
    log('  criteri 1: eix major > Q3 + 3 IQR del propi marcador')
    log('  llindars per marcador [cm]: ' + q.round(2).to_dict().__str__())
    log('  criteri 2: likelihood mediana de DLC < 0.6 (nomes condicio marcada)')
    if len(bad):
        log(bad[['video', 'id', 'task', 'marker', 'patologic', 'major_axis',
                 'qc_fence_cm', 'likelihood_median', 'qc_geom_fail',
                 'qc_lik_fail']].round(3).to_string(index=False))
    log(f'  descartades {len(bad)} de {len(shape)} el·lipses '
        f'({100*len(bad)/len(shape):.1f} %), de {bad.video.nunique()} videos')
    TABLES['qc_excluded'] = bad
    inv = {m: set(g.video) for m, g in bad.groupby('marker')}
    excl = {k: inv.get(CUSTOM_LABELS.get(k, k), set()) for k in COLS_MAG}
    shape_qc = shape[~shape.qc_fail].reset_index(drop=True)
    TABLES['table2_per_participant_ellipse'] = shape
    log(f'  Taula 2 apres del control: {len(shape_qc)} el·lipses · '
        f'{shape_qc.id.nunique()} participants · {shape_qc.video.nunique()} videos')

    # ---------------------------------------------------------- Figura 8 ----
    log('\n-- Fig. 8 · el·lipses agrupades USCP vs NTD (condicio marcada)')
    coll = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, lab in zip(axes, ['USCP', 'NTD']):
        sub = df[(df.patologic == lab) & (df.cut != 'D') & (df.sticker == 'Marked')]
        leg = hdr_panel(ax, sub, COLS_MAG, lab, collect=coll, label=lab, exclude=excl)
        ax.set_xlim(-60, 60); ax.set_ylim(-30, 90)
        panel_label(ax, 'ab'[list(axes).index(ax)])
    spatial_legend(fig, leg)
    save(fig, 'fig08_ellipses_USCP_vs_NTD', out)
    t1 = pd.DataFrame(coll)
    TABLES['table1_pooled_ellipse_group'] = t1
    log('\nTAULA 1 — el·lipse agrupada del 95 % per grup i marcador:')
    log(t1[['label', 'marker', 'n_points', 'n_inside_R95', 'major_axis', 'minor_axis',
            'rho', 'area_ellipse', 'theta_deg', 'circularity_ellipse']].round(3).to_string(index=False))

    # ---------------------------------------------------------- Figura 6 ----
    log('\n-- Fig. 6 · distribucio espacial markerless vs marcada')
    coll = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, lab in zip(axes, ['Markerless', 'Marked']):
        sub = df[(df.sticker == lab) & (df.cut != 'D')]
        leg = hdr_panel(ax, sub, COLS_MAG, lab, collect=coll, label=lab,
                        draw_ellipses=False, exclude=excl)
        ax.set_xlim(-60, 60); ax.set_ylim(-30, 90)
        panel_label(ax, 'ab'[list(axes).index(ax)])
    spatial_legend(fig, leg)
    save(fig, 'fig06_spatial_markerless_vs_marked', out)
    TABLES['fig06_pooled_ellipse_sticker'] = pd.DataFrame(coll)

    # contrastos entre grups
    from statsmodels.stats.multitest import multipletests
    res = []
    for m in shape_qc['marker'].unique():
        dm = shape_qc[shape_qc.marker == m]
        A = dm[dm.patologic == 'USCP']; B = dm[dm.patologic == 'NTD']
        for var in ['major_axis', 'minor_axis', 'area_ellipse', 'rho', 'circularity']:
            p, test, _ = choose_test(A[var], B[var])
            res.append({'marker': m, 'variable': var, 'test': test,
                        'n_USCP': len(A), 'n_NTD': len(B),
                        'USCP_mean': A[var].mean(), 'USCP_sd': A[var].std(ddof=1),
                        'NTD_mean': B[var].mean(), 'NTD_sd': B[var].std(ddof=1),
                        'p_value': p})
        # orientacio: dada axial -> resum circular i test de permutacions
        sa = circ_axial_summary(A['theta_rad']); sb = circ_axial_summary(B['theta_rad'])
        sep_deg, p_perm = circ_axial_permtest(A['theta_rad'].to_numpy(),
                                              B['theta_rad'].to_numpy())
        res.append({'marker': m, 'variable': 'theta (axial)',
                    'test': 'permutacions (angle doblat)',
                    'n_USCP': sa['n'], 'n_NTD': sb['n'],
                    'USCP_mean': sa['mean_axis_deg'], 'USCP_sd': sa['circ_sd_deg'],
                    'NTD_mean': sb['mean_axis_deg'], 'NTD_sd': sb['circ_sd_deg'],
                    'p_value': p_perm, 'separacio_eixos_deg': sep_deg})
    r2 = pd.DataFrame(res)
    r2['p_FDR'] = multipletests(r2.p_value.fillna(1), method='fdr_bh')[1]
    r2['significant_raw'] = r2.p_value <= 0.05
    r2['significant_FDR'] = r2.p_FDR <= 0.05
    TABLES['table2_group_tests'] = r2
    log('\nTAULA 2 — contrastos USCP vs NTD (p sense ajustar i amb FDR de Benjamini-Hochberg):')
    log(r2.round(4).to_string(index=False))
    log(f"\n  significatius sense ajustar: {int(r2.significant_raw.sum())}/{len(r2)}"
        f" · amb FDR: {int(r2.significant_FDR.sum())}/{len(r2)}")

    # asimetria bilateral derivada de la Taula 1
    piv = t1.pivot(index='label', columns='marker', values='area_ellipse')
    ai = lambda r, l: 200 * abs(r - l) / (r + l)
    asym = pd.DataFrame([{'group': g,
                          'AI_scapular_area_%': ai(piv.loc[g, 'RSB'], piv.loc[g, 'LSB']),
                          'AI_pelvic_area_%': ai(piv.loc[g, 'RPSIS'], piv.loc[g, 'LPSIS'])}
                         for g in piv.index])
    TABLES['table1_asymmetry_index'] = asym
    log('\nIndex d asimetria bilateral (area de l el·lipse agrupada):')
    log(asym.round(2).to_string(index=False))
    return t1


# ================================================ PART C: fiabilitat / ICC ===
def part_c(data_dir, out):
    log('\n===== PART C — fiabilitat de l etiquetatge manual =====')
    f = os.path.join(data_dir, 'labeled_data.csv')
    if not os.path.exists(f):
        log('  no hi ha labeled_data.csv'); return
    df = pd.read_csv(f)
    df['id'] = df['id'].astype(str).str.zfill(2)
    df['frame'] = df['frame'].astype(str)
    df['video'] = df[['id', 'image', 'sticker', 'frame']].astype(str).agg('_'.join, axis=1)
    df['clip'] = df[['id', 'image', 'sticker']].astype(str).agg('_'.join, axis=1)
    df['evaluator'] = df['evaluator'].replace({'andoni': 'Expert', 'lares': 'Novice'})
    df['attempt'] = df['attempt'].replace({1: 'First attempt', 2: 'Second attempt'})
    cnt = df.groupby('video').size()
    df = df[df['video'].isin(cnt[cnt == 4].index)].copy()
    markers = ['C7', 'AD', 'AI', 'ID', 'II']
    # coordenades centrades per clip (mediana sobre TOTS els avaluadors i intents),
    # de manera que la magnitud es un desplacament i no una distancia a l origen
    for m in markers:
        for c in (f'{m}_X', f'{m}_Y'):
            df[c] = df[c] - df.groupby('clip')[c].transform('median')
        df[m] = np.sqrt(df[f'{m}_X'] ** 2 + df[f'{m}_Y'] ** 2)
    log(f'  frames complets: {df.video.nunique()} · participants {df.id.nunique()}')

    icc_rows, diff_rows = [], []
    for sticker, dfs in df.groupby('sticker'):
        cond = 'Markerless' if sticker == 'G0' else 'Marked'
        for m in markers:
            for kind, rater, target in [('inter-rater', 'evaluator', 'attempt'),
                                        ('intra-rater', 'attempt', 'evaluator')]:
                sub = dfs.copy()
                sub['target'] = sub['video'] + '_' + sub[target].astype(str)
                try:
                    tab = pg.intraclass_corr(data=sub, targets='target', raters=rater,
                                             ratings=m, nan_policy='omit')
                    tab['Type'] = tab['Type'].astype(str)
                    row = tab[tab.Type.isin(['ICC3', 'ICC(C,1)'])]
                    row = (row if len(row) else tab.iloc[[2]]).iloc[0]
                    cic = 'CI95%' if 'CI95%' in tab.columns else 'CI95'
                    icc = float(row['ICC'])
                    sem = float(sub[m].std(ddof=1) * np.sqrt(max(0.0, 1 - icc)))
                    icc_rows.append({'condition': cond, 'marker': CUSTOM_LABELS[m],
                                     'type': kind, 'ICC3_1': icc,
                                     'CI95_low': row[cic][0], 'CI95_high': row[cic][1],
                                     'p': row['pval'], 'SEM_cm': sem,
                                     'MDC95_cm': 1.96 * np.sqrt(2) * sem,
                                     'n_targets': sub.target.nunique()})
                except Exception as e:
                    log(f'  ICC {kind} {cond} {m}: {e}')
            p = dfs.pivot_table(index='video', columns=['evaluator', 'attempt'], values=m)
            try:
                d_intra = (p[('Expert', 'First attempt')] - p[('Expert', 'Second attempt')]).abs()
                d_inter = (p[('Expert', 'First attempt')] - p[('Novice', 'First attempt')]).abs()
                for nm, d in (('intra-rater', d_intra), ('inter-rater', d_inter)):
                    diff_rows.append({'condition': cond, 'marker': CUSTOM_LABELS[m],
                                      'type': nm, 'mean_cm': d.mean(),
                                      'sd_cm': d.std(ddof=1), 'median_cm': d.median(),
                                      'n': int(d.notna().sum())})
            except KeyError:
                pass
    icc_df, diff_df = pd.DataFrame(icc_rows), pd.DataFrame(diff_rows)
    TABLES['reliability_ICC'] = icc_df
    TABLES['reliability_differences'] = diff_df
    log('\nICC(3,1), SEM i MDC95 (coordenades centrades):')
    log(icc_df.round(4).to_string(index=False))
    log('\nDiferencies absolutes [cm]:')
    log(diff_df.round(3).to_string(index=False))

    if len(icc_df):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
        order = [CUSTOM_LABELS[m] for m in markers]
        for ax, cond in zip(axes, ['Markerless', 'Marked']):
            d = icc_df[icc_df.condition == cond]
            sns.barplot(data=d, x='marker', y='ICC3_1', hue='type', ax=ax,
                        palette=GG2, order=order,
                        hue_order=['inter-rater', 'intra-rater'])
            ax.set_ylim(0, 1.05); ax.set_xlabel('')
            ax.text(0.5, 1.04, cond, transform=ax.transAxes, ha='center',
                    va='bottom', fontsize=FS_TITLE)
            panel_label(ax, 'ab'[list(axes).index(ax)])
            ax.axhline(0.9, color='k', ls='--', lw=1.2)
            style_axes(ax); square(ax)
            if ax.get_legend():
                ax.get_legend().remove()
        axes[0].set_ylabel('ICC(3,1)', labelpad=10); axes[1].set_ylabel('')
        h = [Patch(color=GG2[0], label='inter-rater'),
             Patch(color=GG2[1], label='intra-rater')]
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        fig.legend(handles=h, loc='lower center', ncol=2, frameon=False,
                   fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.01))
        save(fig, 'fig02b_reliability_ICC', out)


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train', default='df_train_full14b.csv')
    ap.add_argument('--test', default='df_test_v2.csv')
    ap.add_argument('--tag', default='')
    ap.add_argument('--only', default='abc')
    ap.add_argument('--raw', default='raw')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log(f'el·lipse del 95 % · n_std = {N_STD_95:.4f} · contorns HDR '
        f'{[f"{int(m*1000)/10}%" for m in HDR_MASSES]} · KDE amb regla de Scott')
    load_silhouette()
    if os.path.isdir(a.raw):
        lt = likelihood_table(a.raw)
        TABLES['likelihood_diagnostics'] = lt
        if len(lt):
            g1 = lt[lt.sticker == 'G1']; g0 = lt[lt.sticker == 'G0']
            log('\n-- Confianca del model (likelihood de DLC) --')
            log('  condicio marcada · mediana per marcador:\n' +
                g1.groupby('marker').likelihood_median.median().round(3).to_string())
            log('  condicio markerless · fraccio de frames < 0.6 per marcador:\n' +
                g0.groupby('marker')['frac_below_0.6'].median().round(3).to_string())
            worst = g1.nsmallest(8, 'likelihood_median')
            log('  8 combinacions marcades amb menys confianca:\n' +
                worst[['id', 'task', 'marker', 'likelihood_median',
                       'frac_below_0.6']].round(3).to_string(index=False))
    t1 = None
    if 'a' in a.only:
        part_a(a.data, a.out, a.test)
    if 'b' in a.only:
        t1 = part_b(a.data, a.out, a.train)
    if 'c' in a.only:
        part_c(a.data, a.out)
    figure2(a.out, t1)
    xl = os.path.join(a.out, f'tables{a.tag}.xlsx')
    with pd.ExcelWriter(xl) as w:
        for n, t in TABLES.items():
            t.to_excel(w, sheet_name=n[:31])
    log(f'\n[taules] {xl}')
    with open(os.path.join(a.out, f'log{a.tag}.txt'), 'w') as fh:
        fh.write('\n'.join(LOGLINES))
    log('FET')


if __name__ == '__main__':
    main()
