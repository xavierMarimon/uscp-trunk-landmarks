#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reconstrucció local dels CSV consolidats del projecte (equivalent a
Datos_1_test.ipynb, Datos_2_dlc.ipynb i Datos_3_kinovea.ipynb, sense Colab).

Sortides a  analisi_regenerada/data/ :
    groundtruth_orig.csv   -> reprodueix groundtruth.csv (id 11 exclos)
    groundtruth_v2.csv     -> INCLOU el participant 11 (dades noves)
    df_train_orig.csv      -> nomes carpeta "n train FET" (com l'original)
    df_train_v2.csv        -> "n train FET" + "n train G0G1" (afegeix 11_02)
    df_test_v2.csv         -> equivalent a df.csv (ids 12 i 14)
    df_train_full14.csv    -> df_train_v2 + files DLC de df_test_v2 (14 participants)
"""
import os
import re
import sys
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(ROOT, "analisi_regenerada", "data")
os.makedirs(OUT, exist_ok=True)

PIXEL_TO_CM = 5.9348 ** (-1)   # calibracio original (tamboret 44 x 34.6 x 30.6 cm)
FS = 50.0                      # Hz, determinat als notebooks originals
MARKERS = ['C7', 'AD', 'AI', 'ID', 'II']


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# Lectors de fitxers bruts (copiats literalment de Datos_1/2/3)
# --------------------------------------------------------------------------
def extract_data_from_kva(files):
    out = []
    for file in files:
        try:
            root = ET.parse(file).getroot()
            rows = []
            for drawing in root.findall('.//TrackableDrawing'):
                tid = drawing.get('id')
                timeline = drawing.find('.//Timeline')
                if timeline is not None:
                    for frame in timeline.findall('.//Frame'):
                        loc = frame.get('location')
                        x, y = loc.split(';') if loc else (None, None)
                        rows.append({'time': frame.get('time'), 'X': x, 'Y': y,
                                     'source_manual': frame.get('source') == 'Manual',
                                     'TrackableDrawing': tid})
            id_map = {c.get('id'): c.get('name') for c in root.findall('.//CrossMark')}
            for r in rows:
                r['TrackableDrawing'] = id_map.get(r['TrackableDrawing'], r['TrackableDrawing'])
            if not rows:
                log('  (buit)', os.path.basename(file))
                continue
            df = pd.DataFrame(rows)
            df['X'] = pd.to_numeric(df['X'], errors='coerce')
            df['Y'] = pd.to_numeric(df['Y'], errors='coerce')
            df['time'] = pd.to_numeric(df['time'], errors='coerce').fillna(0).astype(int)
            piv = df.pivot_table(index='time', columns='TrackableDrawing',
                                 values=['X', 'Y', 'source_manual'], aggfunc='first')
            piv.columns = [f"{trk}_{stat}" for stat, trk in piv.columns]
            piv['source_manual'] = piv.filter(like='source_manual').any(axis=1)
            piv.reset_index(inplace=True)
            piv = piv.drop(columns=piv.filter(like='source_manual').columns[:-1], errors='ignore')
            name = os.path.basename(file).replace('.kva', '')
            parts = name.split('_')
            info = {'type': 'kinovea', 'id': parts[0], 'image': parts[1],
                    'sticker': parts[2], 'cut': parts[3] if len(parts) > 3 else pd.NA,
                    'extension': file[-3:]}
            for k, v in info.items():
                piv[k] = v
            cols = list(info.keys()) + piv.columns[:-len(info)].tolist()
            out.append(piv[cols])
        except Exception as e:
            log(f"  ERROR kva {file}: {e}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def extract_data_from_excel(file_paths):
    blocks = []
    for fp in file_paths:
        try:
            sheet = pd.read_excel(fp, sheet_name=0, header=None)
            per_marker = {}
            for m in MARKERS:
                idx = sheet[sheet[0] == m].index
                if len(idx) < 2:
                    continue
                start = idx[1] + 3
                tail = sheet[start:]
                allnull = tail.isnull().all(axis=1)
                end = tail.index[allnull][0] if allnull.any() else sheet.shape[0]
                td = sheet.iloc[start:end, :3].copy()
                td.columns = ['Time (s)', f'{m}_X', f'{m}_Y']
                per_marker[m] = td
            if not per_marker:
                continue
            merged = per_marker[MARKERS[0]]
            for m in MARKERS[1:]:
                if m in per_marker:
                    merged = pd.merge(merged, per_marker[m], on='Time (s)', how='left')
            name = os.path.basename(fp).replace('.xlsx', '')
            parts = name.split('_')
            info = {'type': 'kinovea', 'id': parts[0], 'image': parts[1],
                    'sticker': parts[2], 'cut': parts[3] if len(parts) > 3 else '0',
                    'extension': fp[-4:]}
            for k, v in info.items():
                merged[k] = v
            blocks.append(merged)
        except Exception as e:
            log(f"  ERROR xlsx {fp}: {e}")
    if not blocks:
        return pd.DataFrame()
    final = pd.concat(blocks, ignore_index=True)
    final.rename(columns={'Time (s)': 'time'}, inplace=True)
    conv = ['time'] + [f'{m}_{c}' for m in MARKERS for c in ('X', 'Y')]
    conv = [c for c in conv if c in final.columns]
    final[conv] = final[conv].apply(pd.to_numeric, errors='coerce')
    return final


def extract_data_from_dlc_csv(fp):
    df = pd.read_csv(fp)
    base = df.iloc[0, 3:].values
    df.columns = ['time'] + [f"{n}_{c}" for n in base[::3] for c in ('X', 'Y', 'likelihood')]
    df = df.drop([0, 1]).reset_index(drop=True)
    df.drop(columns=[c for c in df.columns if c.endswith('_likelihood')], inplace=True)
    parts = os.path.basename(fp).replace('.csv', '').split('_')
    meta = {'type': 'dlc', 'id': parts[0], 'image': parts[1],
            'sticker': parts[2] if len(parts) > 2 else pd.NA, 'cut': '0',
            'extension': fp[-3:]}
    for k, v in meta.items():
        df[k] = v
    for n in base[::3]:
        df[f'{n}_X'] = pd.to_numeric(df[f'{n}_X'], errors='coerce')
        df[f'{n}_Y'] = pd.to_numeric(df[f'{n}_Y'], errors='coerce')
    return df


def collect_dlc(paths):
    frames = []
    for p in paths:
        for r, _, files in os.walk(p):
            for f in files:
                if f.endswith('10000.csv'):
                    frames.append(extract_data_from_dlc_csv(os.path.join(r, f)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------
# Passos comuns de post-processat
# --------------------------------------------------------------------------
def add_video_cols(df):
    def _s(cols):
        return df[cols].map(lambda v: 'nan' if pd.isna(v) else str(v)).agg('_'.join, axis=1)
    df['video'] = _s(['type', 'id', 'image', 'sticker', 'cut'])
    df['video_short'] = _s(['id', 'image', 'sticker'])
    return df


def remove_outliers(df, iterations=3, window_size=50, threshold=2.5):
    """Detecta outliers amb finestra mobil i els interpola (per video)."""
    coord = [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')]
    for _ in range(iterations):
        for video, idx in df.groupby('video').groups.items():
            sub = df.loc[idx, coord]
            rm = sub.rolling(window=window_size, center=True).mean()
            rs = sub.rolling(window=window_size, center=True).std()
            mask = (sub - rm).abs() > threshold * rs
            sub = sub.mask(mask).interpolate(method='linear')
            df.loc[idx, coord] = sub
    return df


def to_cm_and_magnitude(df):
    coord = [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')]
    df[coord] = df[coord] * PIXEL_TO_CM
    for c in coord:
        if c.endswith('_X'):
            cy = c.replace('_X', '_Y')
            if cy in df.columns:
                df[c.replace('_X', '')] = np.sqrt(df[c] ** 2 + df[cy] ** 2)
    return df


def reorder_and_save(df, name):
    fixed = ['time', 'type', 'id', 'image', 'sticker', 'cut', 'extension', 'video', 'video_short']
    fixed = [c for c in fixed if c in df.columns]
    rest = sorted([c for c in df.columns if c not in fixed])
    df = df.reindex(columns=fixed + rest)
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    log(f"  -> {name}: {len(df)} files, ids {sorted(df['id'].unique().tolist())}")
    return df


# --------------------------------------------------------------------------
# 1) GROUND TRUTH (Datos_3_kinovea)
# --------------------------------------------------------------------------
def build_groundtruth(root):
    path = os.path.join(root, 'VideosporanalizarDLC', 'hemi-georgina', 'Kinovea')
    log('[1] Ground truth des de', path)
    d = {}
    for r, _, files in os.walk(path):
        for name in files:
            if name.endswith('.kva') or name.endswith('.xlsx'):
                base = os.path.splitext(name)[0]
                fp = os.path.join(r, name)
                if name.endswith('.kva'):
                    d[base] = fp
                elif base.rsplit('_', 1)[0] not in d:
                    d[base] = fp
    files_all = list(d.values())
    kva = [f for f in files_all if f.endswith('.kva')]
    xls = [f for f in files_all if f.endswith('.xlsx')]
    log(f'  {len(kva)} .kva + {len(xls)} .xlsx')
    df = pd.concat([extract_data_from_kva(kva), extract_data_from_excel(xls)], ignore_index=True)
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = add_video_cols(df)

    def select_best_version(g):
        if (g['cut'] == 'D').any():
            return g[g['cut'] == 'D']
        if ((g['extension'] == 'xlsx') & (g['cut'] != 'C')).any():
            return g[(g['extension'] == 'xlsx') & (g['cut'] != 'C')]
        if g['cut'].notna().any():
            return g[g['cut'].notna()]
        return g

    df = pd.concat([select_best_version(g) for _, g in df.groupby('video_short')], ignore_index=False)
    df = df[df.sticker == 'G1']

    # el vector de temps dels .kva no es fiable -> es recalcula a 50 Hz
    dt = 1.0 / FS
    kva_idx = df.index[df['extension'] == 'kva']
    for _, idx in df.loc[kva_idx].groupby('video_short').groups.items():
        df.loc[idx, 'time'] = np.arange(len(idx)) * dt

    df = to_cm_and_magnitude(df)
    v2 = reorder_and_save(df.copy(), 'groundtruth_v2.csv')
    orig = df[~df['id'].isin(['11'])].copy()
    reorder_and_save(orig, 'groundtruth_orig.csv')
    return v2


# --------------------------------------------------------------------------
# 2) DF_TRAIN (Datos_2_dlc)
# --------------------------------------------------------------------------
def build_train(root, dlc_dirs, out_name):
    log(f'[2] {out_name} des de', dlc_dirs)
    kin_root = os.path.join(root, 'VideosporanalizarDLC', 'n train FET')
    d = {}
    for r, _, files in os.walk(kin_root):
        for name in files:
            if (name.endswith('.kva') or name.endswith('.xlsx')) and ('_C' in name or '_D' in name):
                base = os.path.splitext(name)[0]
                if name.endswith('.kva') or base not in d:
                    d[base] = os.path.join(r, name)
    kva = [f for f in d.values() if f.endswith('.kva')]
    xls = [f for f in d.values() if f.endswith('.xlsx')]
    df_kin = pd.concat([extract_data_from_kva(kva), extract_data_from_excel(xls)],
                       ignore_index=True) if (kva or xls) else pd.DataFrame()
    df_dlc = collect_dlc([os.path.join(root, 'VideosporanalizarDLC', p) for p in dlc_dirs])
    log(f'  DLC: {len(df_dlc)} files; Kinovea: {len(df_kin)} files')
    df = pd.concat([df_dlc, df_kin], ignore_index=True) if len(df_kin) else df_dlc
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = add_video_cols(df)
    df = remove_outliers(df)
    if 'source_manual' in df.columns:
        df.drop(columns='source_manual', inplace=True)
    df = to_cm_and_magnitude(df)
    return reorder_and_save(df, out_name)


# --------------------------------------------------------------------------
# 3) DF_TEST (Datos_1_test)
# --------------------------------------------------------------------------
def build_test(root):
    log('[3] df_test')
    kin_root = os.path.join(root, 'VideosporanalizarDLC', 'hemi-georgina', 'Kinovea', 'n test')
    d = {}
    for r, _, files in os.walk(kin_root):
        for name in files:
            if (name.endswith('.kva') or name.endswith('.xlsx')) and ('_C' in name or '_D' in name):
                base = os.path.splitext(name)[0]
                if name.endswith('.kva') or base not in d:
                    d[base] = os.path.join(r, name)
    kva = [f for f in d.values() if f.endswith('.kva')]
    xls = [f for f in d.values() if f.endswith('.xlsx')]
    df_kin = pd.concat([extract_data_from_kva(kva), extract_data_from_excel(xls)], ignore_index=True)
    df_dlc = collect_dlc([os.path.join(root, 'VideosporanalizarDLC', p)
                          for p in ('n test G1', 'n test G0')])
    log(f'  DLC: {len(df_dlc)} files; Kinovea: {len(df_kin)} files')
    df = pd.concat([df_dlc, df_kin], ignore_index=True)
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = add_video_cols(df)

    # Vector de temps: es reinterpola tot al vector de l'xlsx
    out = []
    for (i, im, st), g in df.groupby(['id', 'image', 'sticker']):
        tref = np.sort(g.loc[g['extension'] == 'xlsx', 'time'].to_numpy())
        if len(tref) == 0:
            continue
        adj = np.linspace(tref[0], tref[-1], len(tref))
        for ext, sub in g.groupby('extension'):
            sub = sub.copy()
            sub['time'] = np.linspace(tref[0], tref[-1], len(sub))
            new = pd.DataFrame(index=range(len(adj)), columns=sub.columns)
            new['time'] = adj
            for col in sub.columns:
                if col == 'time':
                    continue
                if pd.api.types.is_numeric_dtype(sub[col]):
                    new[col] = np.interp(adj, sub['time'].to_numpy(), sub[col].to_numpy())
                else:
                    vals = sub[col].to_numpy()
                    new[col] = vals[0] if len(vals) else pd.NA
            out.append(new)
    df = pd.concat(out, ignore_index=True)
    for c in [c for c in df.columns if c.endswith('_X') or c.endswith('_Y')] + ['time']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = remove_outliers(df)
    if 'source_manual' in df.columns:
        df.drop(columns='source_manual', inplace=True)
    df = to_cm_and_magnitude(df)
    return reorder_and_save(df, 'df_test_v2.csv')


if __name__ == '__main__':
    log('ROOT =', ROOT)
    build_groundtruth(ROOT)
    build_train(ROOT, ('n train FET',), 'df_train_orig.csv')
    tr = build_train(ROOT, ('n train FET', 'n train G0G1'), 'df_train_v2.csv')
    te = build_test(ROOT)
    # 14 participants: entrenament + els dos exclosos (nomes files DLC)
    full = pd.concat([tr, te[te['type'] == 'dlc']], ignore_index=True)
    reorder_and_save(full, 'df_train_full14.csv')
    log('FET')
