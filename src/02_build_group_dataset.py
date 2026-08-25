#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the group-analysis dataset (df_train_full14b.csv).

The train/test split is a property of the pose-estimation model, not of the
cohort, so the group-level analysis uses the DeepLabCut predictions of all
fourteen participants: the twelve whose recordings entered model training
(df_train_v2.csv) plus the DLC rows of the two held-out children
(df_test_v2.csv, type == 'dlc').

Usage:
    python src/02_build_group_dataset.py --data data
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='directory with the consolidated CSVs')
    ap.add_argument('--train', default='df_train_v2.csv')
    ap.add_argument('--test', default='df_test_v2.csv')
    ap.add_argument('--out', default='df_train_full14b.csv')
    a = ap.parse_args()

    tr = pd.read_csv(os.path.join(a.data, a.train))
    te = pd.read_csv(os.path.join(a.data, a.test))
    full = pd.concat([tr, te[te['type'] == 'dlc']], ignore_index=True)
    dest = os.path.join(a.data, a.out)
    full.to_csv(dest, index=False)
    print(f'{dest}: {len(full)} rows, '
          f'{full["id"].nunique()} participants, {full["video"].nunique()} videos')


if __name__ == '__main__':
    main()
