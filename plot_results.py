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
LOG_RE = re.compile('^logs_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)_(\\d+)\\.txt$')
CYCLES_RE = re.compile('cycles=([0-9]+)')

def l2_style(l2_mib: int, idx: int):
    if l2_mib in L2_STYLE:
        return L2_STYLE[l2_mib]
    return (_FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)], _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)], f'L2 {l2_mib} MiB')

def nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0):
        if raw <= mult * base:
            return mult * base
    return 10.0 * base

def parse_cycles(text: str) -> int:
    total = 0
    for line in text.splitlines():
        if 'core' in line:
            continue
        for m in CYCLES_RE.finditer(line):
            total += int(m.group(1))
    return total

def parse_log(path: str):
    name = os.path.basename(path)
    m = LOG_RE.match(name)
    if not m:
        return None
    ts, cores, warps, threads, clusters, l1, l2, l3 = (int(v) for v in m.groups())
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
    return dict(ts=ts, cores=cores, warps=warps, threads=threads, clusters=clusters, l1_kib=l1, l2_mib=l2, l3_mib=l3, cycles=cycles, path=path)

def collect(logs_dir: str, agg: str):
    stats = dict(scanned=0, unmatched=0, invalid=0, ok=0)
    grouped = {}
    for name in sorted(os.listdir(logs_dir)):
        if not (name.startswith('logs_') and name.endswith('.txt')):
            continue
        stats['scanned'] += 1
        rec = parse_log(os.path.join(logs_dir, name))
        if rec is None:
            stats['unmatched' if not LOG_RE.match(name) else 'invalid'] += 1
            continue
        stats['ok'] += 1
        key = (rec['cores'], rec['clusters'], rec['l1_kib'], rec['l2_mib'], rec['l3_mib'], rec['warps'], rec['threads'])
        grouped.setdefault(key, []).append(rec['cycles'])

    def reduce_vals(vals):
        vals = sorted(vals)
        if agg == 'min':
            return vals[0]
        if agg == 'max':
            return vals[-1]
        if agg == 'median':
            n = len(vals)
            return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        return sum(vals) / len(vals)
    data = {k: reduce_vals(v) for k, v in grouped.items()}
    return (data, stats)

def plot_section(cores, clusters, l1_kib, data, l2_vals, l3_vals, warps_vals, threads_vals, out_dir, title_prefix, agg, formats, dpi, xscale):
    nrows, ncols = (len(l3_vals), len(warps_vals))
    fig, axes = plt.subplots(nrows, ncols, figsize=FIGSIZE, squeeze=False, sharey='row')
    fig.subplots_adjust(**LAYOUT)
    fig.suptitle(f'{title_prefix}: cores={cores}, clusters={clusters}, L1 = {l1_kib} KiB', fontsize=SUPTITLE_FONTSIZE)
    if threads_vals:
        lo2 = int(round(math.log2(min(threads_vals))))
        hi2 = int(round(math.log2(max(threads_vals))))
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
    for i, l3 in enumerate(l3_vals):
        row_max = 0.0
        for j, warps in enumerate(warps_vals):
            ax = axes[i][j]
            ax.grid(True, color='0.9', linewidth=0.6, which='both')
            ax.set_axisbelow(True)
            series = []
            for idx, l2 in enumerate(l2_vals):
                color, marker, label = l2_style(l2, idx)
                xs, ys = ([], [])
                for t in threads_vals:
                    v = data.get((cores, clusters, l1_kib, l2, l3, warps, t))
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
                ax.plot(section_best[0], section_best[1], marker='*', markerfacecolor=STAR_COLOR, markeredgecolor='black', markeredgewidth=0.8, markersize=STAR_MARKERSIZE, linestyle='none', zorder=5, clip_on=False)
            if xscale == 'log':
                ax.set_xscale('log', base=2)
                ax.set_xlim(*x_lim)
                ax.set_xticks(x_major)
                ax.set_xticks(x_minor, minor=True)
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_xticks(list(threads_vals))
            if i == 0:
                ax.set_title(f'Warps = {warps}')
            if i == nrows - 1:
                ax.set_xlabel('Threads')
        if row_max > 0:
            step = nice_step(row_max / n_y_target)
            n_y_cells = max(1, math.ceil(row_max / step - 1e-09))
        else:
            step, n_y_cells = (1.0, 1)
        ax0 = axes[i][0]
        ax0.set_ylim(0.0, step * n_y_cells)
        ax0.set_yticks([k * step for k in range(n_y_cells + 1)])
        ax0.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    for i, l3 in enumerate(l3_vals):
        bb = axes[i][0].get_position()
        y = (bb.y0 + bb.y1) / 2.0
        fig.text(ROW_LABEL_X, y, f'L3 = {l3} MiB', rotation=90, ha='center', va='center', fontsize=10)
        fig.text(ROW_YLABEL_X, y, 'Cycles', rotation=90, ha='center', va='center', fontsize=10)
    legend_handles.append(Line2D([], [], marker='*', markerfacecolor=STAR_COLOR, markeredgecolor='black', markeredgewidth=0.8, linestyle='none', markersize=STAR_MARKERSIZE))
    legend_labels.append('Best in section')
    fig.legend(legend_handles, legend_labels, loc='lower center', ncol=len(legend_labels), frameon=False, bbox_to_anchor=(0.5, 0.008), fontsize=10)
    os.makedirs(out_dir, exist_ok=True)
    base = f'{title_prefix.replace(' ', '_')}_optimization_sections_cores{cores}_clusters{clusters}_l1_{l1_kib}kib'
    written = []
    for fmt in formats:
        path = os.path.join(out_dir, f'{base}.{fmt}')
        fig.savefig(path, dpi=dpi, format=fmt)
        written.append(path)
    plt.close(fig)
    return written

def main():
    ap = argparse.ArgumentParser(description='Графики optimization sections по логам перебора')
    ap.add_argument('--logs-dir', default=os.path.join(SCRIPT_DIR, 'logs'), help='каталог с логами logs_*.txt')
    ap.add_argument('--out-dir', default=os.path.join(SCRIPT_DIR, 'plots'), help='каталог для графиков')
    ap.add_argument('--title-prefix', default='vortex-bfs-soc-Epinions1', help='префикс заголовка, напр. vortex-bfs-526')
    ap.add_argument('--agg', choices=['min', 'max', 'median', 'mean'], default='min', help='агрегат по повторам одной конфигурации [min]')
    ap.add_argument('--formats', default='png,pdf', help='форматы вывода через запятую [png,pdf]')
    ap.add_argument('--xscale', choices=['log', 'linear'], default='log', help='шкала оси X: log (основание 2, как в эталоне) [log]')
    ap.add_argument('--dpi', type=int, default=DPI)
    args = ap.parse_args()
    if not os.path.isdir(args.logs_dir):
        sys.stderr.write(f'нет каталога с логами: {args.logs_dir}\n')
        return 1
    data, stats = collect(args.logs_dir, args.agg)
    print(f'логов просмотрено: {stats['scanned']}, валидных: {stats['ok']}, отброшено: {stats['invalid'] + stats['unmatched']}')
    if not data:
        sys.stderr.write('нет валидных логов — рисовать нечего\n')
        return 1
    cores_vals = sorted({k[0] for k in data})
    clusters_vals = sorted({k[1] for k in data})
    l1_vals = sorted({k[2] for k in data})
    l2_vals = sorted({k[3] for k in data})
    l3_vals = sorted({k[4] for k in data})
    warps_vals = sorted({k[5] for k in data})
    threads_vals = sorted({k[6] for k in data})
    print(f'cores={cores_vals}')
    print(f'clusters={clusters_vals}')
    print(f'L1(KiB)={l1_vals}')
    print(f'L2(MiB)={l2_vals}')
    print(f'L3(MiB)={l3_vals}')
    print(f'warps={warps_vals}')
    print(f'threads={threads_vals}')
    formats = [f.strip().lower() for f in args.formats.split(',') if f.strip()]
    triples = sorted({(k[0], k[1], k[2]) for k in data})
    for cores, clusters, l1 in triples:
        paths = plot_section(cores, clusters, l1, data, l2_vals, l3_vals, warps_vals, threads_vals, args.out_dir, args.title_prefix, args.agg, formats, args.dpi, args.xscale)
        for p in paths:
            print(f'  -> {p}')
    best_key = min(data, key=lambda k: data[k])
    print(f'\nлучшая конфигурация: cores={best_key[0]} clusters={best_key[1]} L1={best_key[2]} KiB L2={best_key[3]} MiB L3={best_key[4]} MiB warps={best_key[5]} threads={best_key[6]} -> {int(data[best_key])} cycles')
    return 0
if __name__ == '__main__':
    sys.exit(main())
