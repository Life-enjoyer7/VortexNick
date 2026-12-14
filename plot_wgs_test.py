#!/usr/bin/env python3
import argparse
import math
import os
import re
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
FIGSIZE = (20.5, 13.2)
DPI = 100
LAYOUT = dict(left=0.0398, right=0.9925, top=0.9078, bottom=0.1051, wspace=0.0534, hspace=0.192)
ROW_LABEL_X = 0.0111
ROW_YLABEL_X = 0.0187
SUPTITLE_FONTSIZE = 15
L2_STYLE = {1: ('#1f77b4', 'o', 'L2 1 MiB'), 4: ('#ff7f0e', 's', 'L2 4 MiB'), 16: ('#2ca02c', '^', 'L2 16 MiB')}
_FALLBACK_COLORS = ['#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
_FALLBACK_MARKERS = ['D', 'v', 'P', 'X', '<', '>']
MARKERSIZE = 7
STAR_MARKERSIZE = 13
STAR_COLOR = 'gold'
LOG_RE = re.compile('^logs_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_wgs(\\d+)\\.txt$')
CYCLES_RE = re.compile('cycles=([0-9]+)')

def l2_style(l2_mib, idx):
    if l2_mib in L2_STYLE:
        return L2_STYLE[l2_mib]
    return (_FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)], _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)], f'L2 {l2_mib} MiB')

def nice_step(raw):
    if raw <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0):
        if raw <= mult * base:
            return mult * base
    return 10.0 * base

def parse_cycles(text):
    total = 0
    for line in text.splitlines():
        if 'core' in line:
            continue
        for m in CYCLES_RE.finditer(line):
            total += int(m.group(1))
    return total

def parse_log(path):
    name = os.path.basename(path)
    m = LOG_RE.match(name)
    if not m:
        return None
    cores, warps, threads, clusters, l1, l2, l3, wgs = (int(v) for v in m.groups())
    with open(path, encoding='utf-8', errors='replace') as f:
        content = f.read()
    mrc = re.search('^RETURN CODE:\\s*(-?\\d+)', content, re.M)
    if mrc is None or int(mrc.group(1)) != 0:
        return None
    ms = re.search('---STDOUT---\\n(.*?)\\n---STDERR---', content, re.S)
    stdout = ms.group(1) if ms else content
    if 'env: none' in stdout:
        return None
    if 'CHECK acc' not in stdout:
        return None
    if 'VERIFY:' in content:
        return None
    cycles = parse_cycles(stdout)
    if cycles <= 0:
        return None
    k = wgs // threads
    return dict(cores=cores, warps=warps, threads=threads, clusters=clusters, l1_kib=l1, l2_mib=l2, l3_mib=l3, wgs=wgs, k=k, cycles=cycles)

def collect(logs_dir):
    data = {}
    fixed = None
    for name in sorted(os.listdir(logs_dir)):
        if not (name.startswith('logs_') and name.endswith('.txt')):
            continue
        rec = parse_log(os.path.join(logs_dir, name))
        if rec is None:
            continue
        key = (rec['k'], rec['warps'], rec['threads'], rec['l2_mib'])
        data[key] = min(rec['cycles'], data.get(key, rec['cycles']))
        if fixed is None:
            fixed = dict(cores=rec['cores'], clusters=rec['clusters'], l1_kib=rec['l1_kib'], l3_mib=rec['l3_mib'])
    return (data, fixed)

def plot_section(cores, clusters, l1_kib, l3_mib, k_values, warps_values, threads_values, l2_values, data, out_dir, title_prefix, dpi):
    nrows, ncols = (len(k_values), len(warps_values))
    fig, axes = plt.subplots(nrows, ncols, figsize=FIGSIZE, squeeze=False)
    fig.subplots_adjust(**LAYOUT)
    fig.suptitle(f'{title_prefix}: cores={cores}, clusters={clusters}, L1 = {l1_kib} KiB, L3 = {l3_mib} MiB', fontsize=SUPTITLE_FONTSIZE)
    if threads_values:
        lo2 = int(round(math.log2(min(threads_values))))
        hi2 = int(round(math.log2(max(threads_values))))
    else:
        lo2, hi2 = (3, 6)
    x_lim = (2.0 ** (lo2 - 0.15), 2.0 ** (hi2 + 1))
    x_major = [2.0 ** k for k in range(lo2, hi2 + 1)]
    x_minor = [2.0 ** (k + 0.5) for k in range(lo2, hi2 + 1)]
    n_x_cells = 2 * (hi2 - lo2 + 1)
    bb0 = axes[0][0].get_position()
    ax_w_in = bb0.width * FIGSIZE[0]
    ax_h_in = bb0.height * FIGSIZE[1]
    cell_w_in = ax_w_in / max(1, n_x_cells)
    n_y_target = max(2, int(round(ax_h_in / cell_w_in))) if cell_w_in > 0 else 5
    legend_handles, legend_labels = ([], [])
    for i, k in enumerate(k_values):
        row_max = 0.0
        for j, warps in enumerate(warps_values):
            ax = axes[i][j]
            ax.grid(True, color='0.9', linewidth=0.6, which='both')
            ax.set_axisbelow(True)
            series = []
            for idx, l2 in enumerate(l2_values):
                color, marker, label = l2_style(l2, idx)
                xs, ys = ([], [])
                for t in threads_values:
                    v = data.get((k, warps, t, l2))
                    if v is not None:
                        xs.append(t)
                        ys.append(v)
                if xs:
                    series.append((color, marker, label, xs, ys))
                    row_max = max(row_max, max(ys))
            section_best = None
            for color, marker, label, xs, ys in series:
                ax.plot(xs, ys, color=color, marker=marker, linestyle='none', markersize=MARKERSIZE, label=label, clip_on=False)
                if label not in legend_labels:
                    legend_labels.append(label)
                    legend_handles.append(Line2D([], [], color=color, marker=marker, linestyle='none', markersize=MARKERSIZE))
                for x, y in zip(xs, ys):
                    if section_best is None or y < section_best[1]:
                        section_best = (x, y)
            if section_best is not None:
                bx, by = section_best
                ax.plot(bx, by, marker='*', markerfacecolor=STAR_COLOR, markeredgecolor='black', markeredgewidth=0.8, markersize=STAR_MARKERSIZE, linestyle='none', zorder=5, clip_on=False)
                rightmost = bool(threads_values) and bx >= max(threads_values)
                ax.annotate(f'{int(round(by)):_}', xy=(bx, by), xytext=(-7 if rightmost else 7, 5), textcoords='offset points', fontsize=8, ha='right' if rightmost else 'left', va='bottom', color='black', zorder=6, clip_on=False, bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.75))
            ax.set_xscale('log', base=2)
            ax.set_xlim(*x_lim)
            ax.set_xticks(x_major)
            ax.set_xticks(x_minor, minor=True)
            ax.xaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.set_title(f'Warps = {warps}')
            if i == nrows - 1:
                ax.set_xlabel('Threads')
        if row_max > 0:
            step = nice_step(row_max / n_y_target)
            n_y_cells = max(1, math.ceil(row_max / step - 1e-09))
        else:
            step, n_y_cells = (1.0, 1)
        y_ticks = [k * step for k in range(n_y_cells + 1)]
        for j in range(ncols):
            axj = axes[i][j]
            axj.set_ylim(0.0, step * n_y_cells)
            axj.set_yticks(y_ticks)
            axj.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            axj.tick_params(axis='y', labelleft=True)
    for i, k in enumerate(k_values):
        bb = axes[i][0].get_position()
        y = (bb.y0 + bb.y1) / 2.0
        fig.text(ROW_LABEL_X, y, f'k = {k}', rotation=90, ha='center', va='center', fontsize=10)
        fig.text(ROW_YLABEL_X, y, 'Cycles', rotation=90, ha='center', va='center', fontsize=10)
    legend_handles.append(Line2D([], [], marker='*', markerfacecolor=STAR_COLOR, markeredgecolor='black', markeredgewidth=0.8, linestyle='none', markersize=STAR_MARKERSIZE))
    legend_labels.append('Best in section')
    fig.legend(legend_handles, legend_labels, loc='lower center', ncol=len(legend_labels), frameon=False, bbox_to_anchor=(0.5, 0.008), fontsize=10)
    os.makedirs(out_dir, exist_ok=True)
    base = f'{title_prefix.replace(' ', '_')}_k_sweep_cores{cores}_clusters{clusters}_l1_{l1_kib}kib_l3_{l3_mib}mib'
    path = os.path.join(out_dir, f'{base}.png')
    fig.savefig(path, dpi=dpi, format='png')
    plt.close(fig)
    return [path]

def main():
    ap = argparse.ArgumentParser(description='Графики WGS-теста по логам log_wgs_all_cores/')
    ap.add_argument('--logs-dir', default=os.path.join(SCRIPT_DIR, 'log_k_sweep'))
    ap.add_argument('--out-dir', default=os.path.join(SCRIPT_DIR, 'plots'))
    ap.add_argument('--title-prefix', default='vortex-pr-email-Enron-k')
    ap.add_argument('--dpi', type=int, default=DPI)
    args = ap.parse_args()
    if not os.path.isdir(args.logs_dir):
        sys.stderr.write(f'нет каталога с логами: {args.logs_dir}\n')
        return 1
    data, fixed = collect(args.logs_dir)
    if not data or fixed is None:
        sys.stderr.write('нет валидных логов — рисовать нечего\n')
        return 1
    cores, clusters = (fixed['cores'], fixed['clusters'])
    l1, l3 = (fixed['l1_kib'], fixed['l3_mib'])
    k_values = sorted({k[0] for k in data})
    warps_values = sorted({k[1] for k in data})
    threads_values = sorted({k[2] for k in data})
    l2_values = sorted({k[3] for k in data})
    print(f'cores={cores} clusters={clusters} L1={l1} L3={l3}')
    print(f'k={k_values}')
    print(f'warps={warps_values}')
    print(f'threads={threads_values}')
    print(f'L2={l2_values}')
    paths = plot_section(cores, clusters, l1, l3, k_values, warps_values, threads_values, l2_values, data, args.out_dir, args.title_prefix, args.dpi)
    for p in paths:
        print(f'  -> {p}')
    best = min(data, key=lambda k: data[k])
    print(f'\nлучшая точка: k={best[0]} warps={best[1]} threads={best[2]} l2={best[3]} -> {int(data[best]):_} cycles')
    return 0
if __name__ == '__main__':
    sys.exit(main())
