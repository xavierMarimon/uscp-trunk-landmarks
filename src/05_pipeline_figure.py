#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figura 1 — diagrama original del manuscrit, corregit i ampliat.

En comptes de redibuixar-lo, es fa servir el diagrama original com a base —amb els
seus logotips, icones i il·lustracions— i s'hi superposen, en vectorial i amb el
mateix estil, les correccions i els blocs que hi falten:

  * «Ellipsoid fitting» -> «Ellipse fitting»  (les el·lipses son 2D)
  * la likelihood, com a sortida de l estimacio de pose al costat de les coordenades
  * el bloc de control de qualitat (criteri geometric + confianca del model)
  * la nota que la particio entrenament/test es del model i que els catorze
    participants entren a l analisi de grup
  * les metriques de fiabilitat que ja es calculen (ICC, SEM, MDC95)
"""
import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# colors mostrejats del diagrama original
PURPLE_FILL = '#C99AC7'
PURPLE_INNER = '#AE67AB'
PURPLE_EDGE = '#3B1039'
ORANGE_FILL = '#E8A87C'
ORANGE_EDGE = '#8A4B22'
BLUE_FILL = '#A3CDE8'
GREY_FILL = '#F2F2F2'
GREY_EDGE = '#8C8C8C'

FS = 12          # pt; amb dpi=100 i 1 px de dades = 1 px, 12 pt ~ 17 px (com l original)


def rbox(ax, x0, y0, x1, y1, face, edge, lw=2.2, dashed=False, r=10):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f'round,pad=0,rounding_size={r}',
                                facecolor=face, edgecolor=edge, linewidth=lw,
                                linestyle=(0, (5, 3)) if dashed else '-', zorder=4))


def txt(ax, x, y, s, size=FS, color='white', weight='bold', ha='center', va='center'):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=6, linespacing=1.3)


def arrow(ax, p0, p1, rad=0.0, lw=2.2, color='#1A1A1A', style=None):
    cs = style if style else f'arc3,rad={rad}'
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=18,
                                 lw=lw, color=color, zorder=5,
                                 connectionstyle=cs))


def build(src, out):
    img = Image.open(src).convert('RGB')
    W, H = img.size
    EXTRA = 175                      # espai afegit a sota per al bloc nou
    canvas = Image.new('RGB', (W, H + EXTRA), 'white')
    canvas.paste(img, (0, 0))

    dpi = 100
    fig = plt.figure(figsize=(W / dpi, (H + EXTRA) / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(canvas), zorder=0)
    ax.set_xlim(0, W); ax.set_ylim(H + EXTRA, 0); ax.axis('off')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans',
                                       'DejaVu Sans']

    # ---- 1. «Ellipsoid fitting» -> «Ellipse fitting» -----------------------
    rbox(ax, 1038, 659, 1226, 696, PURPLE_INNER, PURPLE_EDGE, lw=2.4, r=9)
    txt(ax, 1132, 678, 'Ellipse fitting', size=FS)

    # ---- 2. la likelihood com a sortida de l estimacio de pose -------------
    txt(ax, 1412, 410, 'coordinates + likelihood', size=FS,
        color=ORANGE_EDGE, weight='normal')
    txt(ax, 1412, 434, 'for every frame', size=FS,
        color=ORANGE_EDGE, weight='normal')

    # ---- 3. bloc de control de qualitat ------------------------------------
    y0, y1 = H + 20, H + 150
    ymid = (y0 + y1) / 2
    rbox(ax, 840, y0, 1295, y1, PURPLE_FILL, PURPLE_EDGE, lw=2.2, r=12)
    txt(ax, 1067, y0 + 22, 'Quality Control', size=FS)
    rbox(ax, 862, y0 + 44, 1058, y1 - 14, PURPLE_INNER, PURPLE_EDGE, lw=2.0, r=8)
    txt(ax, 960, y0 + 68, 'Geometric criterion', size=FS)
    txt(ax, 960, y0 + 92, 'Q3 + 3 × IQR', size=FS, weight='normal')
    rbox(ax, 1078, y0 + 44, 1274, y1 - 14, PURPLE_INNER, PURPLE_EDGE, lw=2.0, r=8)
    txt(ax, 1176, y0 + 68, 'Model confidence', size=FS)
    txt(ax, 1176, y0 + 92, 'likelihood ≥ 0.6', size=FS, weight='normal')

    # fletxes: s ancoren al centre del costat de cada caixa
    arrow(ax, (514, 813), (840, ymid),                 # preprocessat -> control
          style='angle3,angleA=90,angleB=0')   # surt vertical, entra horitzontal
    arrow(ax, (1067, y0), (1067, 715), rad=0.0)        # control -> analisi
    txt(ax, 1085, (y0 + 715) / 2, 'screened ellipses', size=FS,
        color=PURPLE_EDGE, weight='normal', ha='left')

    # ---- 4. metriques de fiabilitat ja calculades --------------------------
    txt(ax, 941, 818, 'ICC(3,1) · SEM · MDC$_{95}$', size=FS,
        color=PURPLE_EDGE, weight='normal')

    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(out, f'fig01_pipeline_corrected.{ext}'),
                    dpi=300 if ext == 'png' else None,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('fig01_pipeline_corrected generada (png 600 dpi, pdf, svg)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='assets/pipeline_diagram_base.png')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    build(a.src, a.out)
