import os
import glob
import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
import seaborn as sns
import pandas as pd
import numpy as np

from functions import parse_fasta, calculate_aa_composition
from reward_utils import TARGET_FREQ, ESSENTIAL_AAS, INTERCHANGEABLE_GROUPS, PRECURSOR_PRODUCT_GROUPS, configure_target_frequencies
from reward_utils import digestibility_score as _digestibility_score, _cleavage_sites, _fragment_lengths, _PEPSIN_P1, _TRYPSIN_P1

def _seq_cleavage_metrics(seq):
    """Return (cv, max_gap) for a sequence using combined pepsin+trypsin sites."""
    if not seq:
        return None, None
    pep  = _cleavage_sites(seq, _PEPSIN_P1, block_before_p=False)
    tryp = _cleavage_sites(seq, _TRYPSIN_P1, block_before_p=True)
    sites = sorted(set(pep) | set(tryp))
    frags = _fragment_lengths(len(seq), sites)
    if not frags:
        return None, None
    max_gap = max(frags)
    if len(frags) >= 2:
        mean_g = sum(frags) / len(frags)
        std_g  = (sum((g - mean_g) ** 2 for g in frags) / len(frags)) ** 0.5
        cv = std_g / mean_g if mean_g > 0 else 0.0
    else:
        cv = 0.0
    return cv, max_gap

# ── Paper-ready style configuration ─────────────────────────────────────────
# Unified cool palette: blues → teals → greens
# Warm orange reserved exclusively for thresholds / warnings
#
# DESIGN RULES:
#   Boxplots (single)   → steel-blue edges, pale sky fill (transparent)
#   Boxplots (grouped)  → baseline=steel-blue, div_boost=seafoam, both transparent
#   Bar charts (AA)     → dark navy target, sage best-seq, pale sage adjusted
#                          (different hues from boxplots so they read as a separate chart)
#   Deviation bars      → emerald positive, coral negative (neither matches best-seq sage)
#   Line plots          → same as boxplot group colors
#   Losses              → steel-blue train, seafoam eval, aqua ESS
#   Thresholds          → warm orange (the ONLY warm color)
# ─────────────────────────────────────────────────────────────────────────────
_PAL = {
    # ── Boxplot family (blue spectrum) ──────────────────────────
    'primary':      '#2B6E99',  # steel blue – single boxplot edges, baseline
    'light_fill':   '#D2EAF5',  # pale sky blue – single boxplot fill (alpha ~0.45)
    'median':       '#134B6E',  # dark navy blue – median line (dark, not warm)
    # ── Grouped boxplot / line-plot second color ────────────────
    'div_boost':    '#3AAFA9',  # bright teal-green – clearly different from steel blue
    'div_fill':     '#C6EFEC',  # pale mint – div_boost box fill
    # ── Bar chart family (shifted: navy + sage) ─────────────────
    'target_bar':   '#1D3557',  # dark navy slate – Target bars
    'observed_bar': '#81B29A',  # muted sage green – Best Sequence bars
    'adjusted_bar': '#C8DFD7',  # pale sage – Group-adjusted hatched bars
    # ── Deviation bars (distinct from best-seq sage) ────────────
    'pos_diff':     '#2EC4B6',  # bright aqua-green – positive deviations
    'neg_diff':     '#D95F5F',  # muted coral – negative deviations
    # ── Threshold / warning (the only warm color) ───────────────
    'threshold':    '#E8642B',  # warm orange
    # ── Loss / aux ──────────────────────────────────────────────
    'train_loss':   '#1D3557',  # dark navy – train loss (stands out)
    'eval_loss':    '#E07A5F',  # terracotta/salmon – eval loss (warm, distinct)
    'ess_color':    '#81B29A',  # sage green – ESS (muted, secondary axis)
    'secondary':    '#48B5A0',  # seafoam – penalty / generic second line
    'accent':       '#7EC8C8',  # pastel aqua – kept for misc
    # ── Neutral / chrome ────────────────────────────────────────
    'neutral':      '#A0A0A0',  # mid grey – zero lines, spines, outlines
    'bg':           '#FAFAFA',  # near-white figure background
    'axes_bg':      '#FFFFFF',  # pure white axes background
    'text':         '#2B2B2B',  # near-black text
    'grid':         '#ECECEC',  # subtle grid
    # ── Dual-score comparison ───────────────────────────────────
    'original_bar': '#A0A0A0',  # grey – unconstrained
    'constrained_bar':'#2B6E99',# steel blue – constrained
    'penalty_line': '#134B6E',  # dark navy
}

# Aliases for backward compat
_PAL['baseline']  = _PAL['primary']
_PAL['tertiary']  = _PAL['pos_diff']
_PAL['negative']  = _PAL['neg_diff']

_GROUP_PALETTE = {'baseline': _PAL['baseline'], 'div_boost': _PAL['div_boost']}
_BAR_PALETTE   = {'target': _PAL['target_bar'], 'observed': _PAL['observed_bar'], 'adjusted': _PAL['adjusted_bar']}


def _transparent_grouped_boxplot(ax, data, x, y, hue, group_order=None,
                                  width=0.65, flier_kw=None):
    """Draw grouped seaborn boxplot then patch face alpha so fills are translucent."""
    fills   = {'baseline': _PAL['light_fill'], 'div_boost': _PAL['div_fill']}
    edges   = {'baseline': _PAL['primary'],    'div_boost': _PAL['div_boost']}
    from matplotlib.colors import to_rgba
    if flier_kw is None:
        flier_kw = dict(marker='o', markersize=2.5, alpha=0.35)
    sns.boxplot(x=x, y=y, hue=hue, data=data, ax=ax,
                palette=edges, width=width, flierprops=flier_kw)
    # Patch each box: transparent fill, keep edge color
    import matplotlib.patches as mpatches
    groups = group_order or sorted(data[hue].unique())
    for patch in ax.patches:
        if not isinstance(patch, mpatches.PathPatch):
            continue
        fc = patch.get_facecolor()
        # Determine which group this box belongs to by matching edge color
        matched = None
        for grp, ec in edges.items():
            r, g, b, _ = to_rgba(ec)
            pr, pg, pb, _ = fc
            if abs(r - pr) < 0.05 and abs(g - pg) < 0.05 and abs(b - pb) < 0.05:
                matched = grp
                break
        if matched:
            fill_rgba = to_rgba(fills[matched], alpha=0.40)
            patch.set_facecolor(fill_rgba)
            patch.set_edgecolor(to_rgba(edges[matched], alpha=0.9))
            patch.set_linewidth(0.8)
    # Fix median lines → dark, visible
    for line in ax.lines:
        # Median lines are the ones inside boxes; they have 2 points and are horizontal
        xd = line.get_xdata()
        if len(xd) == 2 and xd[0] != xd[1]:
            yd = line.get_ydata()
            if yd[0] == yd[1]:  # horizontal → likely median
                line.set_color(_PAL['median'])
                line.set_linewidth(1.6)

# Apply global rcParams
plt.rcParams.update({
    'figure.facecolor':     _PAL['bg'],
    'axes.facecolor':       _PAL['axes_bg'],
    'axes.edgecolor':       _PAL['neutral'],
    'axes.labelcolor':      _PAL['text'],
    'axes.titlesize':       13,
    'axes.labelsize':       11,
    'axes.linewidth':       0.8,
    'axes.grid':            True,
    'grid.color':           _PAL['grid'],
    'grid.linewidth':       0.5,
    'grid.alpha':           0.6,
    'xtick.color':          _PAL['text'],
    'ytick.color':          _PAL['text'],
    'xtick.labelsize':      9,
    'ytick.labelsize':      9,
    'xtick.major.width':    0.6,
    'ytick.major.width':    0.6,
    'font.family':          'sans-serif',
    'font.sans-serif':      ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size':            10,
    'text.color':           _PAL['text'],
    'legend.frameon':       True,
    'legend.framealpha':    0.9,
    'legend.edgecolor':     '#CCCCCC',
    'legend.fontsize':      9,
    'figure.dpi':           150,
    'savefig.dpi':          200,
    'savefig.bbox':         'tight',
    'savefig.pad_inches':   0.15,
})

sns.set_style('whitegrid', {
    'axes.facecolor': _PAL['axes_bg'],
    'grid.color':     _PAL['grid'],
})


def _make_boxplot_palette(n):
    """Return a list of n colors cycling through the primary palette."""
    base = [_PAL['primary'], _PAL['secondary'], _PAL['tertiary'],
            _PAL['accent'], _PAL['negative']]
    return [base[i % len(base)] for i in range(n)]


def _style_ax(ax, xlabel='', ylabel='', title=''):
    """Apply consistent styling to an axes object."""
    if xlabel:
        ax.set_xlabel(xlabel, fontweight='medium')
    if ylabel:
        ax.set_ylabel(ylabel, fontweight='medium')
    if title:
        ax.set_title(title, fontsize=13, fontweight='semibold', pad=10)
    ax.tick_params(axis='both', which='major', length=4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(_PAL['neutral'])

# ── End style configuration ─────────────────────────────────────────────────


def plot_summary(run_dir):
    metrics_dir = os.path.join(run_dir, "metrics")
    plots_dir   = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load config to get filter parameters
    config_path = os.path.join(run_dir, "config.json")
    filter_params = {}
    length_filter_params = {}
    if os.path.exists(config_path):
        try:
            with open(config_path) as f:
                config = json.load(f)
                filter_params = {
                    'base': config.get('training', {}).get('filter_init_quantile_base', 0.10),
                    'increment': config.get('training', {}).get('filter_init_quantile_increment', 0.02),
                    'cap': config.get('training', {}).get('filter_init_quantile_cap', 0.35)
                }
                length_filter_params = {
                    'enabled': config.get('training', {}).get('length_filter_enabled', False),
                    'min': config.get('training', {}).get('length_filter_min'),
                    'max': config.get('training', {}).get('length_filter_max')
                }
        except Exception as e:
            print(f"Warning: Could not load filter parameters from config: {e}")

    # Process detailed metrics for boxplots
    detailed_metrics_files = glob.glob(os.path.join(metrics_dir, "detailed_metrics_iteration_*.json"))

    def extract_iteration_and_suffix(path):
        """Extract numeric iteration and optional suffix from metrics filename."""
        base = os.path.basename(path)
        m = re.search(r"iteration_(\d+)(.*?)\.json$", base)
        if not m:
            return None, ""
        return int(m.group(1)), (m.group(2) or "")

    def extract_iteration(path):
        it, _ = extract_iteration_and_suffix(path)
        return it

    def suffix_to_group(suffix):
        return suffix.lstrip("_") if suffix else "baseline"

    def _format_count_label(value):
        return f"{int(round(value))}"

    def _safe_numeric(value, default=float('-inf')):
        if isinstance(value, (int, float)) and np.isfinite(value):
            return float(value)
        return default

    def aa_deviation_penalty(seq, essential_tol=0.30, nonessential_tol=0.60, zero_target_tol=0.002, eps=1e-9):
        if not seq or not TARGET_FREQ:
            return float('inf')

        comp = calculate_aa_composition([seq])
        essential_set = set(ESSENTIAL_AAS)
        nonessential_set = set(TARGET_FREQ.keys()) - essential_set

        penalty = 0.0
        for aa, target in TARGET_FREQ.items():
            observed = comp.get(aa, 0.0)
            if target <= eps:
                if aa == 'Q':
                    if observed > zero_target_tol:
                        penalty += (observed - zero_target_tol) / max(zero_target_tol, eps)
                elif observed > eps:
                    penalty += observed / max(eps, 1.0)
                continue

            tol = essential_tol if aa in essential_set else nonessential_tol
            if aa not in essential_set and aa not in nonessential_set:
                tol = nonessential_tol

            allowed = target * tol + eps
            excess = max(0.0, abs(observed - target) - allowed)
            penalty += excess / allowed if allowed > 0 else excess

        return penalty

    file_iters = []
    for fp in detailed_metrics_files:
        it, suffix = extract_iteration_and_suffix(fp)
        if it is not None:
            file_iters.append((it, fp, suffix))
    file_iters.sort(key=lambda x: x[0])

    all_data = {}
    all_detailed_records = []
    iterations = []
    for it, fpath, suffix in file_iters:
        iterations.append(it)
        with open(fpath) as f:
            data = json.load(f)
        group = suffix_to_group(suffix)
        for record in data:
            detailed_record = dict(record)
            detailed_record['iteration'] = it
            detailed_record['group'] = group
            all_detailed_records.append(detailed_record)
            for key, value in record.items():
                if isinstance(value, (int, float)):
                    if key not in all_data:
                        all_data[key] = []
                    all_data[key].append({'iteration': it, 'value': value, 'group': group})

    # boxplots for rewards, lengths, comp_scores, perplexity
    plot_metrics = {
        "reward": "Reward",
        "length": "Sequence Length",
        "composition_score": "Composition Score",
        "solubility_score": "Solubility Score",
        "perplexity": "Perplexity",
        "cv_inter_site_spacing_combined": "CV (inter-site spacing)",
        "max_uncleavable_gap_combined": "Max uncleavable gap (AA)",
    }

    from matplotlib.colors import to_rgba as _to_rgba
    _boxprops     = dict(facecolor=_to_rgba(_PAL['light_fill'], 0.50),
                         edgecolor=_PAL['primary'], linewidth=0.8)
    _medianprops  = dict(color=_PAL['median'], linewidth=1.8)
    _whiskerprops = dict(color=_PAL['primary'], linewidth=0.8)
    _capprops     = dict(color=_PAL['primary'], linewidth=0.8)
    _flierprops   = dict(marker='o', markerfacecolor=_PAL['neutral'], markeredgecolor='none',
                         markersize=3, alpha=0.45)

    for name, ylabel in plot_metrics.items():
        if name in all_data:
            df = pd.DataFrame(all_data[name])
            df_main = df
            if 'group' in df.columns and df['group'].nunique() > 1 and (df['group'] == 'baseline').any():
                df_main = df[df['group'] == 'baseline'].copy()

            if name == "perplexity":
                eps = 1e-6
                df_log = df_main.copy()
                df_log["value"] = np.log10(np.clip(df_log["value"].astype(float), eps, None))

                fig, ax = plt.subplots(figsize=(12, 5))
                sns.boxplot(x='iteration', y='value', data=df_log, ax=ax,
                            boxprops=_boxprops, medianprops=_medianprops,
                            whiskerprops=_whiskerprops, capprops=_capprops,
                            flierprops=_flierprops, width=0.6)
                unique_iters = sorted(df_log['iteration'].unique())
                if len(unique_iters) > 1:
                    ax.set_xticks(range(len(unique_iters)))
                    ax.set_xticklabels([str(it) if idx % 5 == 0 else '' for idx, it in enumerate(unique_iters)])
                _style_ax(ax, 'Iteration', r'$\log_{10}$ Perplexity', 'Model Perplexity per Iteration')
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, "perplexity_distribution_log10.png"))
                plt.close(fig)

                if df['group'].nunique() > 1:
                    fig, ax = plt.subplots(figsize=(13, 5.5))
                    _transparent_grouped_boxplot(ax, df_log, x='iteration', y='value', hue='group')
                    unique_iters = sorted(df_log['iteration'].unique())
                    if len(unique_iters) > 1:
                        ax.set_xticks(range(len(unique_iters)))
                        ax.set_xticklabels([str(it) if idx % 5 == 0 else '' for idx, it in enumerate(unique_iters)])
                    _style_ax(ax, 'Iteration', r'$\log_{10}$ Perplexity', 'Model Perplexity by Group')
                    ax.legend(title='Group', title_fontsize=9)
                    fig.tight_layout()
                    fig.savefig(os.path.join(plots_dir, "perplexity_distribution_log10_by_group.png"))
                    plt.close(fig)

                continue

            # Calculate filter thresholds for this metric
            metric_thresholds = {}
            if filter_params and name in ['reward', 'composition_score']:
                for it in df_main['iteration'].unique():
                    it_data = df_main[df_main['iteration'] == it]['value']
                    if len(it_data) > 0:
                        quantile = min(filter_params['base'] + it * filter_params['increment'], 
                                     filter_params['cap'])
                        threshold = it_data.quantile(quantile)
                        metric_thresholds[it] = threshold

            fig, ax = plt.subplots(figsize=(12, 5))
            sns.boxplot(x='iteration', y='value', data=df_main, ax=ax,
                        boxprops=_boxprops, medianprops=_medianprops,
                        whiskerprops=_whiskerprops, capprops=_capprops,
                        flierprops=_flierprops, width=0.6)
            
            unique_iters = sorted(df_main['iteration'].unique())
            if len(unique_iters) > 1:
                ax.set_xticks(range(len(unique_iters)))
                ax.set_xticklabels([str(it) if idx % 5 == 0 else '' for idx, it in enumerate(unique_iters)])
            
            # Filter threshold markers
            if metric_thresholds:
                unique_iters = sorted(df_main['iteration'].unique())
                for idx, it in enumerate(unique_iters):
                    if it in metric_thresholds:
                        ax.hlines(y=metric_thresholds[it], xmin=idx-0.35, xmax=idx+0.35, 
                                colors=_PAL['threshold'], linestyles='dashed', linewidth=1.3, 
                                label='Filter Threshold' if idx == 0 else '', alpha=0.8)
                ax.legend(loc='upper left')
            
            if name == "length" and length_filter_params.get('enabled'):
                if length_filter_params.get('min') is not None:
                    ax.axhline(y=length_filter_params['min'], color=_PAL['threshold'], linestyle='--', 
                              linewidth=1.3, label=f"Min ({length_filter_params['min']})", alpha=0.8)
                if length_filter_params.get('max') is not None:
                    ax.axhline(y=length_filter_params['max'], color=_PAL['negative'], linestyle='--', 
                              linewidth=1.3, label=f"Max ({length_filter_params['max']})", alpha=0.8)
                ax.legend(loc='upper left')
            
            _style_ax(ax, 'Iteration', ylabel, f'{ylabel} per Iteration')
            fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, f"{name}_distribution.png"))
            plt.close(fig)

            # Grouped by suffix (baseline vs variants) if available
            if 'group' in df.columns and df['group'].nunique() > 1:
                fig, ax = plt.subplots(figsize=(13, 5.5))
                _transparent_grouped_boxplot(ax, df, x='iteration', y='value', hue='group')
                
                unique_iters = sorted(df['iteration'].unique())
                if len(unique_iters) > 1:
                    ax.set_xticks(range(len(unique_iters)))
                    ax.set_xticklabels([str(it) if idx % 5 == 0 else '' for idx, it in enumerate(unique_iters)])
                
                if metric_thresholds:
                    unique_iters = sorted(df['iteration'].unique())
                    for idx, it in enumerate(unique_iters):
                        if it in metric_thresholds:
                            ax.hlines(y=metric_thresholds[it], xmin=idx-0.35, xmax=idx+0.35, 
                                    colors=_PAL['threshold'], linestyles='dashed', linewidth=1.3, 
                                    label='Filter Threshold' if idx == 0 else '', alpha=0.8)
                    ax.legend(title='Group', title_fontsize=9)
                
                if name == "length" and length_filter_params.get('enabled'):
                    if length_filter_params.get('min') is not None:
                        ax.axhline(y=length_filter_params['min'], color=_PAL['threshold'], linestyle='--', 
                                  linewidth=1.3, label=f"Min ({length_filter_params['min']})", alpha=0.8)
                    if length_filter_params.get('max') is not None:
                        ax.axhline(y=length_filter_params['max'], color=_PAL['negative'], linestyle='--', 
                                  linewidth=1.3, label=f"Max ({length_filter_params['max']})", alpha=0.8)
                    ax.legend(title='Group', title_fontsize=9)
                
                _style_ax(ax, 'Iteration', ylabel, f'{ylabel} by Group')
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, f"{name}_distribution_by_group.png"))
                plt.close(fig)

    # Plot dual scores (original vs constrained) if available
    dual_score_pairs = [
        ("reward", "reward_original", "Reward"),
        ("composition_score", "composition_score_original", "Composition Score")
    ]
    
    for constrained_name, original_name, label in dual_score_pairs:
        if constrained_name in all_data and original_name in all_data:
            # Prepare data for dual score comparison
            df_constrained = pd.DataFrame(all_data[constrained_name])
            df_original = pd.DataFrame(all_data[original_name])
            
            # Merge on iteration and group
            df_comparison = df_constrained.copy()
            df_comparison.columns = ['iteration', 'constrained_value', 'group']
            df_orig_values = df_original[['iteration', 'value', 'group']].copy()
            df_orig_values.columns = ['iteration', 'original_value', 'group']
            
            # Create comparison dataframe
            comparison_data = []
            groups = sorted(set(df_constrained['group'].unique()) & set(df_original['group'].unique()))
            for it in sorted(df_constrained['iteration'].unique()):
                for grp in groups:
                    const_vals = df_constrained[(df_constrained['iteration'] == it) & (df_constrained['group'] == grp)]['value'].tolist()
                    orig_vals = df_original[(df_original['iteration'] == it) & (df_original['group'] == grp)]['value'].tolist()
                    
                    if const_vals and orig_vals:
                        comparison_data.append({
                            'iteration': it,
                            'group': grp,
                            'constrained_mean': np.mean(const_vals),
                            'constrained_std': np.std(const_vals),
                            'original_mean': np.mean(orig_vals),
                            'original_std': np.std(orig_vals),
                            'penalty_mean': np.mean(orig_vals) - np.mean(const_vals)
                        })
            
            if comparison_data:
                df_comp = pd.DataFrame(comparison_data)
                
                # Plot 1: Original vs Constrained side by side
                fig, ax = plt.subplots(figsize=(13, 5.5))
                x = np.arange(len(df_comp))
                width = 0.35
                
                ax.bar(x - width/2, df_comp['original_mean'], width, label='Original (Unconstrained)', 
                       yerr=df_comp['original_std'], capsize=3, alpha=0.85,
                       color=_PAL['neutral'], edgecolor='white', linewidth=0.5)
                ax.bar(x + width/2, df_comp['constrained_mean'], width, label='Constrained', 
                       yerr=df_comp['constrained_std'], capsize=3, alpha=0.85,
                       color=_PAL['primary'], edgecolor='white', linewidth=0.5)
                
                _style_ax(ax, 'Iteration', f'Mean {label}',
                          f'{label}: Original vs Constrained')
                ax.set_xticks(x)
                ax.set_xticklabels([f"Iter {row['iteration']} ({row['group']})" for _, row in df_comp.iterrows()], 
                                 rotation=45, ha='right', fontsize=8)
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(plots_dir, f"{constrained_name}_dual_scores_comparison.png"))
                plt.close(fig)
                
                # Plot 2: Penalty over iterations
                if 'penalty_mean' in df_comp.columns and (df_comp['penalty_mean'] > 1e-6).any():
                    fig, ax = plt.subplots(figsize=(10, 5))
                    
                    colors_cycle = [_PAL['primary'], _PAL['secondary'], _PAL['tertiary']]
                    for ci, grp in enumerate(df_comp['group'].unique()):
                        df_grp = df_comp[df_comp['group'] == grp].sort_values('iteration')
                        ax.plot(df_grp['iteration'], df_grp['penalty_mean'], marker='o', 
                               label=f'{grp.capitalize()}', linewidth=2, markersize=5,
                               color=colors_cycle[ci % len(colors_cycle)])
                    
                    _style_ax(ax, 'Iteration', f'{label} Penalty',
                              f'Constraint Penalty Over Iterations ({label})')
                    ax.legend()
                    fig.tight_layout()
                    fig.savefig(os.path.join(plots_dir, f"{constrained_name}_penalty_trend.png"))
                    plt.close(fig)

    # plot losses + ESS per epoch across iterations
    loss_files = glob.glob(os.path.join(metrics_dir, "losses_iteration_*.json"))
    if loss_files:
        # Extract iteration numbers robustly and sort numerically
        file_iters = []
        for fpath in loss_files:
            it = extract_iteration(fpath)
            if it is not None:
                file_iters.append((it, fpath))
        file_iters.sort(key=lambda x: x[0])

        if file_iters:
            num_plots = len(file_iters)
            cols = int(num_plots**0.5)
            rows = (num_plots + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 3.5), squeeze=False)
            axes = axes.flatten()

            for i, (it, fpath) in enumerate(file_iters):
                with open(fpath) as f:
                    hist = json.load(f)
                epochs = [h['epoch'] for h in hist]
                tr = [h['train_loss'] for h in hist]
                ev = [h['eval_loss'] for h in hist]
                ess = [h.get('ess_mean') for h in hist]
                
                ax = axes[i]
                ax.plot(epochs, tr, label='Train', color=_PAL['train_loss'], linewidth=1.5)
                ax.plot(epochs, ev, '--', label='Eval', color=_PAL['eval_loss'], linewidth=1.5)
                if any(e is not None for e in ess):
                    try:
                        ax2 = ax.twinx()
                        ax2.plot(epochs, ess, color=_PAL['ess_color'], alpha=0.7, label='ESS', linewidth=1.2)
                        ax2.set_ylabel('ESS', color=_PAL['ess_color'], fontsize=8)
                        ax2.tick_params(axis='y', labelcolor=_PAL['ess_color'], labelsize=7)
                        lines1, labels1 = ax.get_legend_handles_labels()
                        lines2, labels2 = ax2.get_legend_handles_labels()
                        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right',
                                  fontsize=7, framealpha=0.8)
                    except Exception:
                        pass
                else:
                    ax.legend(fontsize=7, framealpha=0.8)
                ax.set_title(f'Iter {it}', fontsize=9, fontweight='medium')
                ax.set_xlabel('Epoch', fontsize=8)
                ax.set_ylabel('Loss', fontsize=8)
                ax.tick_params(labelsize=7)

            for i in range(num_plots, len(axes)):
                axes[i].set_visible(False)

            fig.suptitle('Training Loss per Epoch Across Iterations', fontsize=14, fontweight='semibold')
            fig.tight_layout(rect=[0, 0.02, 1, 0.95])
            fig.savefig(os.path.join(plots_dir, 'losses_per_epoch_grid.png'))
            plt.close(fig)

    # Amino acid composition heatmap + diversity summaries
    enable_heatmaps = False
    summary_paths = glob.glob(os.path.join(metrics_dir, "summary_metrics_iteration_*.json"))
    summary_file_iters = []
    for fpath in summary_paths:
        it, suffix = extract_iteration_and_suffix(fpath)
        if it is not None:
            summary_file_iters.append((it, fpath, suffix))
    summary_file_iters.sort(key=lambda x: x[0])

    diversity_records = []

    if summary_file_iters:
        all_compositions = {}
        best_seq_metrics = {}
        all_compositions_essential = {}
        best_seq_metrics_essential = {}

        def meets_essential_constraint(seq, eps=1e-9):
            comp = calculate_aa_composition([seq])
            for aa, target in TARGET_FREQ.items():
                observed = comp.get(aa, 0.0)
                if aa in ESSENTIAL_AAS:
                    # Essentials: cannot be below target, but can be up to +30% more
                    if observed < target - eps:
                        return False
                    if observed > target * 1.30 + eps:
                        return False
                else:
                    # Non-essentials: ±50%
                    if target <= 0:
                        if observed > eps:
                            return False
                    else:
                        if abs(observed - target) > target * 0.50 + eps:
                            return False
            return True

        for it, fpath, suffix in summary_file_iters:
            try:
                with open(fpath) as f:
                    summary = json.load(f)

                iteration = summary['iteration']
                group = suffix_to_group(suffix)

                diversity_records.append({
                    'iteration': iteration,
                    'group': group,
                    'unique_ratio': summary.get('unique_ratio'),
                    'avg_levenshtein_distance': summary.get('avg_levenshtein_distance'),
                    'num_sequences': summary.get('num_sequences')
                })

                best_seq = summary.get("best_sequence")

                if best_seq:
                    composition = calculate_aa_composition([best_seq])
                    all_compositions[iteration] = composition

                    _bs_cv, _bs_gap = _seq_cleavage_metrics(best_seq)
                    best_seq_metrics[iteration] = {
                        'cos_sim': summary.get("best_cosine", float('nan')),
                        'comp_score': summary.get("best_composition", float('nan')),
                        'reward': summary.get("best_reward", float('nan')),
                        'length': len(best_seq),
                        'perplexity': summary.get("best_perplexity", float('nan')),
                        'selection_mode': summary.get("best_selection_mode", "unknown"),
                        'dig_cv': _bs_cv if _bs_cv is not None else float('nan'),
                        'dig_max_gap': float(_bs_gap) if _bs_gap is not None else float('nan'),
                    }

                # Best sequence that satisfies essential/non-essential constraints
                detailed_path = os.path.join(metrics_dir, f"detailed_metrics_iteration_{iteration}{suffix}.json")
                if os.path.exists(detailed_path):
                    with open(detailed_path) as dfp:
                        detailed = json.load(dfp)
                    compliant = [r for r in detailed if meets_essential_constraint(r.get("sequence", ""))]
                    if compliant:
                        best_comp = max(compliant, key=lambda r: r.get("composition_score", float('-inf')))
                        best_comp_seq = best_comp.get("sequence", "")
                        if best_comp_seq:
                            composition = calculate_aa_composition([best_comp_seq])
                            all_compositions_essential[iteration] = composition
                            best_seq_metrics_essential[iteration] = {
                                'cos_sim': best_comp.get("cosine_similarity", float('nan')),
                                'comp_score': best_comp.get("composition_score", float('nan')),
                                'reward': best_comp.get("reward", float('nan')),
                                'length': len(best_comp_seq),
                                'perplexity': best_comp.get("perplexity", float('nan'))
                            }
            except (ValueError, IndexError, KeyError) as e:
                print(f"Skipping file {fpath} due to error: {e}")
                continue

        if all_compositions:
            sorted_iterations = sorted(all_compositions.keys())
            df_comp = pd.DataFrame({it: all_compositions[it] for it in sorted_iterations}).T
            df_comp = df_comp.sort_index()

            # Prepare metrics dataframe for the top heatmap
            metrics_to_plot = {it: best_seq_metrics[it] for it in sorted_iterations if it in best_seq_metrics}

            if metrics_to_plot:
                # Create DF with iterations as columns, metrics as index
                metrics_df = pd.DataFrame(metrics_to_plot)
                # Ensure columns (iterations) are sorted numerically
                metrics_df = metrics_df[sorted(metrics_df.columns)]

                # --- Plotting Function ---
                def plot_composite_heatmap(main_df, metrics_df, title, filename, main_cmap='viridis', center_main=None):
                    # Enforce amino-acid row order according to TARGET_FREQ declaration
                    aa_order = list(TARGET_FREQ.keys())
                    # main_df has AA on index and iterations on columns
                    # Reindex to desired order and fill missing with 0 for clarity
                    try:
                        main_df = main_df.reindex(aa_order).fillna(0)
                    except Exception:
                        # If reindex fails for any reason, proceed without hard failure
                        pass
                    # Dynamically scale figure width with number of iterations so columns remain readable
                    num_iters = main_df.shape[1]
                    # ~0.6 inch per iteration, minimum width 12"
                    fig_width = max(12, num_iters * 0.6)
                    fig_height = 12
                    # Tweak font sizes based on number of iterations
                    if num_iters <= 15:
                        annot_size = 10
                        xtick_size = 10
                    elif num_iters <= 25:
                        annot_size = 8
                        xtick_size = 9
                    elif num_iters <= 40:
                        annot_size = 6
                        xtick_size = 8
                    else:
                        # Too many columns: hide annotations on main heatmap for clarity
                        annot_size = 5
                        xtick_size = 7
                    show_main_ann = num_iters <= 40
                    # Separate metrics for heatmap vs. text annotation
                    heatmap_metrics = metrics_df.loc[['comp_score', 'reward']]
                    text_metrics = metrics_df.loc[['length', 'perplexity']]

                    # Create a figure with a GridSpec layout
                    fig = plt.figure(figsize=(fig_width, fig_height))
                    # Adjust height_ratios to accommodate the two metric sections
                    gs = fig.add_gridspec(2, 2, width_ratios=(20, 1), height_ratios=(2, 10),
                                          left=0.1, right=0.9, bottom=0.1, top=0.9,
                                          wspace=0.05, hspace=0.1)

                    # Create a nested GridSpec for the top two heatmaps
                    gs_top = gs[0, 0].subgridspec(2, 1, hspace=0.0)

                    ax_text = fig.add_subplot(gs_top[0, 0])
                    ax_heatmap = fig.add_subplot(gs_top[1, 0], sharex=ax_text)
                    ax_main = fig.add_subplot(gs[1, 0])
                    cax_main = fig.add_subplot(gs[1, 1])

                    fig.suptitle(title, fontsize=16, y=0.95)

                    # Top section for text-based metrics (length, perplexity)
                    sns.heatmap(text_metrics, ax=ax_text, annot=True, fmt=".2f", cbar=False,
                                cmap=['#E5E4E2'], annot_kws={"size": max(6, annot_size)})
                    ax_text.set_yticklabels(ax_text.get_yticklabels(), rotation=0)
                    plt.setp(ax_text.get_xticklabels(), visible=False)
                    ax_text.set_xticks([])
                    ax_text.set_yticks(ax_text.get_yticks(), ax_text.get_yticklabels(), rotation=0)

                    # Middle section for heatmap metrics (cos_sim, reward)
                    sns.heatmap(heatmap_metrics, ax=ax_heatmap, cmap='YlOrRd', annot=True, fmt=".2f",
                                cbar=False, annot_kws={"size": max(6, annot_size)})
                    ax_heatmap.set_yticklabels(ax_heatmap.get_yticklabels(), rotation=0)
                    plt.setp(ax_heatmap.get_xticklabels(), visible=False)

                    # Main heatmap
                    sns.heatmap(
                        main_df,
                        ax=ax_main,
                        cmap=main_cmap,
                        center=center_main,
                        annot=show_main_ann,
                        fmt=".2f",
                        cbar_ax=cax_main,
                        annot_kws={"size": annot_size} if show_main_ann else None
                    )
                    ax_main.set_xlabel('Iteration')
                    ax_main.set_ylabel('Amino Acid')
                    ax_main.tick_params(axis='x', labelrotation=90, labelsize=xtick_size)
                    ax_main.tick_params(axis='y', labelsize=10)
                    
                    # Make essential amino acids bold on y-axis
                    yticklabels = ax_main.get_yticklabels()
                    for label in yticklabels:
                        aa = label.get_text()
                        if aa in ESSENTIAL_AAS:
                            label.set_weight('bold')

                    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
                    plt.close()

                def plot_interchangeable_group_tradeoffs(best_counts, best_seq_length, best_seq_comp_score_str, title, filename):
                    if not INTERCHANGEABLE_GROUPS:
                        return

                    num_groups = len(INTERCHANGEABLE_GROUPS)
                    fig, axes = plt.subplots(num_groups, 1, figsize=(11, max(3.8, 3.5 * num_groups)), squeeze=False)
                    axes = axes.flatten()

                    for ax, group in zip(axes, INTERCHANGEABLE_GROUPS):
                        members = group.get('members', [])
                        group_name = group.get('name', '/'.join(members) if members else 'group')
                        group_target = float(group.get('target', sum(TARGET_FREQ.get(aa, 0.0) for aa in members)))
                        member_targets = [float(TARGET_FREQ.get(aa, 0.0)) * best_seq_length for aa in members]
                        member_best = [float(best_counts.get(aa, 0)) for aa in members]
                        member_delta = [best - target for best, target in zip(member_best, member_targets)]

                        x = np.arange(len(members))
                        width = 0.32
                        bars_target = ax.bar(x - width/2, member_targets, width, label='Target',
                                             alpha=0.85, color=_PAL['target_bar'], edgecolor='white', linewidth=0.5)
                        bars_best = ax.bar(x + width/2, member_best, width, label='Best Sequence',
                                           alpha=0.85, color=_PAL['observed_bar'], edgecolor='white', linewidth=0.5)

                        for bars in (bars_target, bars_best):
                            for bar in bars:
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height,
                                        _format_count_label(height),
                                        ha='center', va='bottom', fontsize=8)

                        for idx, aa in enumerate(members):
                            delta = member_delta[idx]
                            ax.text(x[idx], max(member_targets[idx], member_best[idx]) + max(1.0, best_seq_length * 0.01),
                                    f'{delta:+.1f}', ha='center', va='bottom', fontsize=9,
                                    color=_PAL['text'])

                        observed_total = sum(member_best)
                        target_total = sum(member_targets)
                        ax.text(
                            0.02,
                            0.98,
                            f'Group target: {group_target:.4f}\nTarget total: {target_total:.1f}\nObserved total: {observed_total:.1f}\nDelta: {observed_total - target_total:+.1f}',
                            transform=ax.transAxes,
                            fontsize=8.5,
                            va='top',
                            bbox=dict(boxstyle='round,pad=0.35', facecolor=_PAL['bg'],
                                      alpha=0.9, edgecolor=_PAL['neutral'])
                        )

                        _style_ax(ax, 'Amino Acid', 'Count',
                                  f'{group_name}: {" / ".join(members)}')
                        ax.set_xticks(x)
                        ax.set_xticklabels(members)
                        ax.legend(fontsize=9)

                    fig.suptitle(
                        f'{title}\nLength: {best_seq_length} | Comp. Score: {best_seq_comp_score_str}',
                        fontsize=13, fontweight='semibold', y=0.995,
                    )
                    fig.tight_layout(rect=[0, 0, 1, 0.97])
                    fig.savefig(os.path.join(plots_dir, filename), dpi=300)
                    plt.close(fig)

                def project_group_adjusted_counts(observed_counts, target_counts):
                    adjusted = dict(observed_counts)
                    notes = []
                    changed_members = set()
                    pair_members = set()

                    for group in INTERCHANGEABLE_GROUPS:
                        members = [aa for aa in group.get('members', []) if aa in adjusted]
                        if len(members) < 2:
                            continue
                        pair_members.update(members)

                        observed_total = int(round(sum(observed_counts.get(aa, 0) for aa in members)))
                        if observed_total <= 0:
                            continue

                        target_weights = [max(float(TARGET_FREQ.get(aa, 0.0)), 0.0) for aa in members]
                        w_sum = sum(target_weights)
                        if w_sum <= 0:
                            target_weights = [max(float(target_counts.get(aa, 0)), 0.0) for aa in members]
                            w_sum = sum(target_weights)
                        if w_sum <= 0:
                            continue

                        raw = [observed_total * (w / w_sum) for w in target_weights]
                        floors = [int(np.floor(v)) for v in raw]
                        remainder = observed_total - sum(floors)
                        frac_order = sorted(
                            range(len(raw)),
                            key=lambda idx: (raw[idx] - floors[idx]),
                            reverse=True,
                        )
                        for idx in frac_order[:max(0, remainder)]:
                            floors[idx] += 1

                        for aa, val in zip(members, floors):
                            if adjusted.get(aa, 0) != val:
                                changed_members.add(aa)
                            adjusted[aa] = val

                        group_name = group.get('name', '/'.join(members))
                        notes.append(f"{group_name} ({'/'.join(members)}): rebalanced to target proportions")

                    return adjusted, notes, changed_members, pair_members

                def draw_count_comparison(axes, aa_order, target_counts, observed_counts, best_seq_length, best_seq_comp_score_str, title_prefix, dig_str=None):
                    adjusted_counts, group_notes, changed_members, pair_members = project_group_adjusted_counts(observed_counts, target_counts)
                    grouped_members_label = ', '.join(sorted(pair_members)) if pair_members else 'None'

                    # Round to integers so that diff/% are consistent with the bar labels displayed
                    rounded_target = {aa: int(round(target_counts[aa])) for aa in aa_order}
                    rounded_observed = {aa: int(round(observed_counts[aa])) for aa in aa_order}

                    count_diff = {aa: rounded_observed[aa] - rounded_target[aa] for aa in aa_order}
                    count_rel_diff_pct = {
                        aa: ((rounded_observed[aa] - rounded_target[aa]) / rounded_target[aa] * 100) if rounded_target[aa] > 0 else 0
                        for aa in aa_order
                    }

                    adjusted_diff = {aa: int(round(adjusted_counts[aa])) - rounded_target[aa] for aa in aa_order}
                    adjusted_rel_diff_pct = {
                        aa: ((int(round(adjusted_counts[aa])) - rounded_target[aa]) / rounded_target[aa] * 100) if rounded_target[aa] > 0 else 0
                        for aa in aa_order
                    }

                    # Precursor-product sparing: transfer only enough to fill the product deficit.
                    # surplus = how much precursor exceeds its target (available to convert)
                    # deficit = how much product is below its target (needs to be filled)
                    # used    = min(surplus, deficit) — never overshoot the product target
                    pp_products = {g['product']: g['precursor'] for g in PRECURSOR_PRODUCT_GROUPS if 'precursor' in g and 'product' in g}
                    pp_precursors = {g['precursor']: g['product'] for g in PRECURSOR_PRODUCT_GROUPS if 'precursor' in g and 'product' in g}
                    sparing_product = {}    # product_aa  -> count after receiving transfer
                    sparing_precursor = {}  # precursor_aa -> count remaining after transfer
                    for product_aa, precursor_aa in pp_products.items():
                        if precursor_aa in rounded_observed and product_aa in rounded_observed:
                            surplus = max(0, rounded_observed[precursor_aa] - rounded_target.get(precursor_aa, 0))
                            deficit = max(0, rounded_target.get(product_aa, 0) - rounded_observed[product_aa])
                            used = min(surplus, deficit)
                            if used > 0:
                                sparing_product[product_aa] = rounded_observed[product_aa] + used
                                sparing_precursor[precursor_aa] = rounded_observed[precursor_aa] - used
                    sparing_product_rel_pct = {
                        aa: ((sparing_product[aa] - rounded_target[aa]) / rounded_target[aa] * 100) if rounded_target.get(aa, 0) > 0 else 0
                        for aa in sparing_product
                    }
                    sparing_precursor_rel_pct = {
                        aa: ((sparing_precursor[aa] - rounded_target[aa]) / rounded_target[aa] * 100) if rounded_target.get(aa, 0) > 0 else 0
                        for aa in sparing_precursor
                    }

                    x = np.arange(len(aa_order))
                    width = 0.26

                    bars_target = axes[0].bar(
                        x - width,
                        [target_counts[aa] for aa in aa_order],
                        width,
                        label='Target',
                        alpha=0.85,
                        color=_PAL['target_bar'],
                        edgecolor='white',
                        linewidth=0.5,
                    )
                    bars_observed = axes[0].bar(
                        x,
                        [observed_counts[aa] for aa in aa_order],
                        width,
                        label='Best Sequence',
                        alpha=0.85,
                        color=_PAL['observed_bar'],
                        edgecolor='white',
                        linewidth=0.5,
                    )
                    pair_idx = [idx for idx, aa in enumerate(aa_order) if aa in pair_members]
                    if pair_idx:
                        x_pair = np.array([x[idx] for idx in pair_idx], dtype=float)
                        y_pair = np.array([adjusted_counts[aa_order[idx]] for idx in pair_idx], dtype=float)
                        bars_adjusted = axes[0].bar(
                            x_pair + width,
                            y_pair,
                            width,
                            label='Group-adjusted',
                            alpha=0.55,
                            hatch='//',
                            edgecolor=_PAL['neutral'],
                            facecolor=_PAL['adjusted_bar'],
                            linewidth=0.7,
                        )

                    # Subplot 0: sparing bars — product AAs (shows effective count after transfer)
                    _prod0_lbl_done = False
                    for idx, aa in enumerate(aa_order):
                        if aa in sparing_product:
                            _lbl = 'With sparing (product)' if not _prod0_lbl_done else '_nolegend_'
                            _prod0_lbl_done = True
                            _v = sparing_product[aa]
                            axes[0].bar(x[idx] + width, _v, width, label=_lbl,
                                        alpha=0.45, color=_PAL['pos_diff'], hatch='...',
                                        edgecolor='dimgray', linewidth=0.5)
                            axes[0].text(x[idx] + width, _v, _format_count_label(_v),
                                         ha='center', va='bottom', fontsize=7,
                                         color='dimgray', style='italic')
                    # Subplot 0: sparing bars — precursor AAs (shows remaining after transfer)
                    _prec0_lbl_done = False
                    for idx, aa in enumerate(aa_order):
                        if aa in sparing_precursor:
                            _lbl = 'After transfer (precursor)' if not _prec0_lbl_done else '_nolegend_'
                            _prec0_lbl_done = True
                            _v = sparing_precursor[aa]
                            axes[0].bar(x[idx] + width, _v, width, label=_lbl,
                                        alpha=0.45, color=_PAL['threshold'], hatch='\\\\',
                                        edgecolor='dimgray', linewidth=0.5)
                            axes[0].text(x[idx] + width, _v, _format_count_label(_v),
                                         ha='center', va='bottom', fontsize=7,
                                         color='dimgray', style='italic')

                    for bars in [bars_target, bars_observed]:
                        for bar in bars:
                            height = bar.get_height()
                            axes[0].text(
                                bar.get_x() + bar.get_width() / 2.0,
                                height,
                                _format_count_label(height),
                                ha='center',
                                va='bottom',
                                fontsize=8,
                            )

                    for idx in pair_idx:
                        aa = aa_order[idx]
                        if aa not in changed_members:
                            continue
                        y = adjusted_counts[aa]
                        axes[0].text(
                            x[idx] + width,
                            y,
                            _format_count_label(y),
                            ha='center',
                            va='bottom',
                            fontsize=8,
                            color='black',
                        )

                    axes[0].set_xlabel('Amino Acid', fontsize=11, fontweight='medium')
                    axes[0].set_ylabel('Count', fontsize=11, fontweight='medium')
                    dig_part = f' | {dig_str}' if dig_str else ''
                    axes[0].set_title(
                        f'{title_prefix}\n'
                        f'Length: {best_seq_length} | Comp. Score: {best_seq_comp_score_str}{dig_part} | Grouped: {grouped_members_label}',
                        fontsize=12, fontweight='semibold',
                    )
                    axes[0].set_xticks(x)
                    axes[0].legend(fontsize=9)

                    if group_notes:
                        axes[0].text(
                            0.01,
                            0.98,
                            'Grouped: ' + grouped_members_label + '\n' + '\n'.join(group_notes),
                            transform=axes[0].transAxes,
                            fontsize=8,
                            va='top',
                            bbox=dict(boxstyle='round,pad=0.35', facecolor=_PAL['bg'],
                                      alpha=0.9, edgecolor=_PAL['neutral']),
                        )

                    diff_values = [count_diff[aa] for aa in aa_order]
                    colors = [_PAL['negative'] if v < 0 else _PAL['tertiary'] for v in diff_values]
                    lower_width = 0.38
                    bars_diff = axes[1].bar(x - lower_width / 2.0, diff_values, width=lower_width,
                                            alpha=0.8, color=colors, edgecolor='white', linewidth=0.4)

                    for bar in bars_diff:
                        height = bar.get_height()
                        axes[1].text(
                            bar.get_x() + bar.get_width() / 2.0,
                            height,
                            _format_count_label(height),
                            ha='center',
                            va='bottom' if height >= 0 else 'top',
                            fontsize=9,
                        )

                    if pair_idx:
                        x_pair = np.array([x[idx] for idx in pair_idx], dtype=float)
                        y_pair_diff = np.array([adjusted_diff[aa_order[idx]] for idx in pair_idx], dtype=float)
                        axes[1].bar(
                            x_pair + lower_width / 2.0,
                            y_pair_diff,
                            width=lower_width,
                            label='Group-adjusted',
                            alpha=0.55,
                            hatch='//',
                            edgecolor=_PAL['neutral'],
                            linewidth=0.7,
                            facecolor=_PAL['adjusted_bar'],
                            zorder=3,
                        )
                    # Subplot 1: sparing bars (count diff)
                    _prod1_lbl_done = False
                    _prec1_lbl_done = False
                    for idx, aa in enumerate(aa_order):
                        if aa in sparing_product:
                            _lbl = 'With sparing (product)' if not _prod1_lbl_done else '_nolegend_'
                            _prod1_lbl_done = True
                            _v = sparing_product[aa] - rounded_target[aa]
                            axes[1].bar(x[idx] + lower_width / 2.0, _v, width=lower_width,
                                        label=_lbl, alpha=0.45, color=_PAL['pos_diff'], hatch='...',
                                        edgecolor='dimgray', linewidth=0.5, zorder=3)
                            axes[1].text(x[idx] + lower_width / 2.0, _v,
                                         _format_count_label(_v), ha='center',
                                         va='bottom' if _v >= 0 else 'top',
                                         fontsize=8, color='dimgray', style='italic')
                        if aa in sparing_precursor:
                            _lbl = 'After transfer (precursor)' if not _prec1_lbl_done else '_nolegend_'
                            _prec1_lbl_done = True
                            _v = sparing_precursor[aa] - rounded_target[aa]
                            axes[1].bar(x[idx] + lower_width / 2.0, _v, width=lower_width,
                                        label=_lbl, alpha=0.45, color=_PAL['threshold'], hatch='\\\\',
                                        edgecolor='dimgray', linewidth=0.5, zorder=3)
                            axes[1].text(x[idx] + lower_width / 2.0, _v,
                                         _format_count_label(_v), ha='center',
                                         va='bottom' if _v >= 0 else 'top',
                                         fontsize=8, color='dimgray', style='italic')

                    axes[1].axhline(y=0, color=_PAL['neutral'], linestyle='-', linewidth=0.8)
                    _style_ax(axes[1], 'Amino Acid', 'Count Difference',
                              'AA Count Difference (Observed \u2013 Target)')
                    axes[1].set_xticks(x)
                    import matplotlib.patches as _mp
                    _auto_h1, _ = axes[1].get_legend_handles_labels()
                    _obs_h1 = [
                        _mp.Patch(facecolor=_PAL['tertiary'], alpha=0.8, edgecolor='white', label='Observed: above target'),
                        _mp.Patch(facecolor=_PAL['negative'], alpha=0.8, edgecolor='white', label='Observed: below target'),
                    ]
                    axes[1].legend(handles=_obs_h1 + _auto_h1, fontsize=9)

                    rel_pct_values = [int(round(count_rel_diff_pct[aa])) for aa in aa_order]
                    colors_pct = [_PAL['negative'] if v < 0 else _PAL['tertiary'] for v in rel_pct_values]
                    bars_rel = axes[2].bar(x - lower_width / 2.0, rel_pct_values, width=lower_width,
                                           alpha=0.8, color=colors_pct, edgecolor='white', linewidth=0.4)

                    for bar in bars_rel:
                        height = bar.get_height()
                        axes[2].text(
                            bar.get_x() + bar.get_width() / 2.0,
                            height,
                            f'{int(round(height))}%',
                            ha='center',
                            va='bottom' if height >= 0 else 'top',
                            fontsize=9,
                        )

                    if pair_idx:
                        x_pair = np.array([x[idx] for idx in pair_idx], dtype=float)
                        y_pair_rel = np.array([adjusted_rel_diff_pct[aa_order[idx]] for idx in pair_idx], dtype=float)
                        axes[2].bar(
                            x_pair + lower_width / 2.0,
                            y_pair_rel,
                            width=lower_width,
                            label='Group-adjusted',
                            alpha=0.55,
                            hatch='//',
                            edgecolor=_PAL['neutral'],
                            linewidth=0.7,
                            facecolor=_PAL['adjusted_bar'],
                            zorder=3,
                        )

                    # Subplot 2: sparing bars (relative diff %)
                    _prod2_lbl_done = False
                    _prec2_lbl_done = False
                    for idx, aa in enumerate(aa_order):
                        if aa in sparing_product_rel_pct:
                            _lbl = 'With sparing (product)' if not _prod2_lbl_done else '_nolegend_'
                            _prod2_lbl_done = True
                            _sv = int(round(sparing_product_rel_pct[aa]))
                            axes[2].bar(x[idx] + lower_width / 2.0, _sv, width=lower_width,
                                        label=_lbl, alpha=0.45, color=_PAL['pos_diff'], hatch='...',
                                        edgecolor='dimgray', linewidth=0.5, zorder=3)
                            axes[2].text(x[idx] + lower_width / 2.0, _sv, f'{_sv}%',
                                         ha='center', va='bottom' if _sv >= 0 else 'top',
                                         fontsize=8, color='dimgray', style='italic')
                        if aa in sparing_precursor_rel_pct:
                            _lbl = 'After transfer (precursor)' if not _prec2_lbl_done else '_nolegend_'
                            _prec2_lbl_done = True
                            _sv = int(round(sparing_precursor_rel_pct[aa]))
                            axes[2].bar(x[idx] + lower_width / 2.0, _sv, width=lower_width,
                                        label=_lbl, alpha=0.45, color=_PAL['threshold'], hatch='\\\\',
                                        edgecolor='dimgray', linewidth=0.5, zorder=3)
                            axes[2].text(x[idx] + lower_width / 2.0, _sv, f'{_sv}%',
                                         ha='center', va='bottom' if _sv >= 0 else 'top',
                                         fontsize=8, color='dimgray', style='italic')

                    axes[2].axhline(y=0, color=_PAL['neutral'], linestyle='-', linewidth=0.8)
                    _style_ax(axes[2], 'Amino Acid', 'Relative Difference (%)',
                              'AA Relative Difference (%)')
                    axes[2].set_xticks(x)

                    # Annotate x-tick labels for precursor-product pairs
                    pp_label_notes = []
                    _xticklabels = []
                    for aa in aa_order:
                        if aa in pp_precursors:
                            product = pp_precursors[aa]
                            _xticklabels.append(f'{aa}*')
                            if f'{aa}→{product}' not in pp_label_notes:
                                pp_label_notes.append(f'{aa}→{product}')
                        elif aa in pp_products:
                            _xticklabels.append(f'{aa}*')
                        else:
                            _xticklabels.append(aa)
                    axes[2].set_xticklabels(_xticklabels, rotation=0)

                    # Add precursor-product note to ALL 3 subplots
                    if pp_label_notes:
                        _pp_note = '* precursor→product pairs:\n' + ',  '.join(pp_label_notes)
                        for _ax in axes:
                            _ax.text(
                                0.99, 0.98, _pp_note,
                                transform=_ax.transAxes,
                                fontsize=8, va='top', ha='right',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor=_PAL['bg'],
                                          alpha=0.85, edgecolor=_PAL['neutral']),
                            )

                    _auto_h2, _ = axes[2].get_legend_handles_labels()
                    _obs_h2 = [
                        _mp.Patch(facecolor=_PAL['tertiary'], alpha=0.8, edgecolor='white', label='Observed: above target'),
                        _mp.Patch(facecolor=_PAL['negative'], alpha=0.8, edgecolor='white', label='Observed: below target'),
                    ]
                    axes[2].legend(handles=_obs_h2 + _auto_h2, fontsize=9)

                    # Apply same precursor-product annotations to subplots 0 and 1
                    for ax in axes[:2]:
                        ax.set_xticks(np.arange(len(aa_order)))
                        ax.set_xticklabels(_xticklabels, rotation=0)

                    for ax in axes:
                        for idx, label in enumerate(ax.get_xticklabels()):
                            if aa_order[idx] in ESSENTIAL_AAS:
                                label.set_weight('bold')

                if enable_heatmaps:
                    # Plot 1: Absolute Composition
                    plot_composite_heatmap(df_comp.T,
                                           metrics_df,
                                           'Amino Acid Composition per Iteration (Best Sequence)',
                                           'best_seq_aa_composition_heatmap.png')

                    # Plot 2: Absolute Difference
                    target_df = pd.DataFrame(TARGET_FREQ, index=[0])
                    target_df, df_comp_aligned = target_df.align(df_comp, axis=1, copy=False, fill_value=0)
                    abs_diff_df = df_comp_aligned.subtract(target_df.iloc[0], axis=1)

                    plot_composite_heatmap(abs_diff_df.T,
                                           metrics_df,
                                           'Absolute Difference from Target AA Composition (Best Sequence)',
                                           'best_seq_aa_composition_abs_difference_heatmap.png',
                                           main_cmap='coolwarm',
                                           center_main=0)

                    # Plot 3: Relative Difference
                    target_series = target_df.iloc[0]
                    safe_target = target_series.replace(0, 1e-9)
                    rel_diff_df = (df_comp_aligned.subtract(target_series, axis=1)).divide(safe_target, axis=1) * 100

                    plot_composite_heatmap(rel_diff_df.T,
                                           metrics_df,
                                           'Relative Difference from Target AA Composition (%) (Best Sequence)',
                                           'best_seq_aa_composition_rel_difference_heatmap.png',
                                           main_cmap='coolwarm',
                                           center_main=0)

                # Find overall best sequence across iterations (prefer feasibility-constrained picks)
                feasible_iters = [
                    k for k, v in best_seq_metrics.items()
                    if v.get('selection_mode') == 'feasible_reward'
                ]
                if feasible_iters:
                    overall_best_iter = max(
                        feasible_iters,
                        key=lambda k: best_seq_metrics[k]['reward'] if not np.isnan(best_seq_metrics[k]['reward']) else -np.inf,
                    )
                    selection_note = 'feasible_reward'
                else:
                    overall_best_iter = max(
                        best_seq_metrics.keys(),
                        key=lambda k: (
                            best_seq_metrics[k].get('comp_score', float('-inf')) if not np.isnan(best_seq_metrics[k].get('comp_score', float('nan'))) else -np.inf,
                            best_seq_metrics[k]['reward'] if not np.isnan(best_seq_metrics[k]['reward']) else -np.inf,
                        ),
                    )
                    selection_note = 'composition_priority_fallback'
                overall_best_composition = all_compositions[overall_best_iter]
                best_seq_length = best_seq_metrics[overall_best_iter]['length']
                best_seq_comp_score = best_seq_metrics[overall_best_iter].get('comp_score', float('nan'))
                best_seq_comp_score_str = f"{best_seq_comp_score:.4f}" if not np.isnan(best_seq_comp_score) else "N/A"
                best_seq_mode = best_seq_metrics[overall_best_iter].get('selection_mode', 'unknown')
                aa_order = list(TARGET_FREQ.keys())

                ranked_records = [r for r in all_detailed_records if r.get('sequence')]
                ranked_records.sort(
                    key=lambda r: (
                        _safe_numeric(r.get('composition_score')),
                        -aa_deviation_penalty(r.get('sequence', '')),
                        _safe_numeric(r.get('reward')),
                        _safe_numeric(r.get('solubility_score')),
                    ),
                    reverse=True,
                )

                # Plot 4: Best sequence by composition score (same source and ranking as top-50, position 1)
                if ranked_records:
                    top1_record = ranked_records[0]
                    top1_seq = top1_record.get('sequence', '')
                    top1_length = len(top1_seq)
                    top1_comp_score = top1_record.get('composition_score', float('nan'))
                    top1_comp_score_str = f"{top1_comp_score:.4f}" if isinstance(top1_comp_score, (int, float)) and np.isfinite(top1_comp_score) else "N/A"
                    top1_composition = calculate_aa_composition([top1_seq])

                    target_counts = {aa: int(round(TARGET_FREQ[aa] * top1_length)) for aa in TARGET_FREQ}
                    best_seq_counts = {aa: int(round(top1_composition.get(aa, 0) * top1_length)) for aa in TARGET_FREQ}

                    _top1_cv, _top1_gap = _seq_cleavage_metrics(top1_seq)
                    _top1_dig_str = (
                        f"CV: {_top1_cv:.3f} | Max gap: {_top1_gap:.0f} AA"
                        if _top1_cv is not None else None
                    )
                    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
                    draw_count_comparison(
                        axes,
                        aa_order,
                        target_counts,
                        best_seq_counts,
                        top1_length,
                        top1_comp_score_str,
                        'Amino Acid Counts: Best Sequence vs Target (ranked by composition score)',
                        dig_str=_top1_dig_str,
                    )
                    plt.tight_layout()
                    plt.savefig(os.path.join(plots_dir, 'best_seq_count_comparison.png'), dpi=300, bbox_inches='tight')
                    plt.close()

                top_n = min(50, len(ranked_records))
                if top_n > 0:
                    top_records = ranked_records[:top_n]
                    mean_counts = {aa: 0.0 for aa in aa_order}
                    total_length = 0.0
                    total_comp_score = 0.0
                    valid_comp_scores = 0

                    for record in top_records:
                        seq = record.get('sequence', '')
                        if not seq:
                            continue
                        seq_length = len(seq)
                        total_length += seq_length
                        comp = calculate_aa_composition([seq])
                        for aa in aa_order:
                            mean_counts[aa] += comp.get(aa, 0.0) * seq_length
                        comp_score_value = record.get('composition_score')
                        if isinstance(comp_score_value, (int, float)) and np.isfinite(comp_score_value):
                            total_comp_score += float(comp_score_value)
                            valid_comp_scores += 1

                    if top_n > 0:
                        mean_counts = {aa: mean_counts[aa] / top_n for aa in aa_order}
                        mean_length = total_length / top_n if top_n else 0.0
                        mean_target_counts = {aa: TARGET_FREQ[aa] * mean_length for aa in aa_order}
                        mean_comp_score = total_comp_score / valid_comp_scores if valid_comp_scores > 0 else float('nan')

                        _top50_cvs, _top50_gaps = [], []
                        for _r in top_records:
                            _cv, _gap = _seq_cleavage_metrics(_r.get('sequence', ''))
                            if _cv is not None:
                                _top50_cvs.append(_cv)
                                _top50_gaps.append(_gap)
                        _top50_dig_str = (
                            f"CV: {sum(_top50_cvs)/len(_top50_cvs):.3f} | Max gap: {sum(_top50_gaps)/len(_top50_gaps):.1f} AA (mean of top {top_n})"
                            if _top50_cvs else None
                        )

                        fig, axes = plt.subplots(3, 1, figsize=(16, 14))
                        draw_count_comparison(
                            axes,
                            aa_order,
                            mean_target_counts,
                            mean_counts,
                            mean_length,
                            f"{mean_comp_score:.4f}" if np.isfinite(mean_comp_score) else "N/A",
                            f"Amino Acid Counts: Top {top_n} Sequence Mean vs Target (ranked by composition score)",
                            dig_str=_top50_dig_str,
                        )
                        plt.tight_layout()
                        plt.savefig(os.path.join(plots_dir, 'top50_mean_count_comparison.png'), dpi=300, bbox_inches='tight')
                        plt.close()


            # Digestibility over iterations (best sequence per iteration)
            if best_seq_metrics:
                _dig_iters = sorted(k for k in best_seq_metrics if not np.isnan(best_seq_metrics[k].get('dig_cv', float('nan'))))
                if _dig_iters:
                    _cvs  = [best_seq_metrics[it]['dig_cv']      for it in _dig_iters]
                    _gaps = [best_seq_metrics[it]['dig_max_gap']  for it in _dig_iters]

                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

                    ax1.plot(_dig_iters, _cvs, color=_PAL['primary'], linewidth=1.8, marker='o', markersize=3)
                    ax1.axhline(y=1.0, color=_PAL['threshold'], linestyle='--', linewidth=1.2, alpha=0.8, label='CV=1 (random)')
                    ax1.set_ylabel('CV (inter-site spacing)', fontsize=11)
                    ax1.set_title('Digestibility of Best Sequence per Iteration\n(pepsin + trypsin combined cleavage sites)', fontsize=12, fontweight='semibold')
                    ax1.legend(fontsize=9)
                    _style_ax(ax1, '', 'CV', '')

                    ax2.plot(_dig_iters, _gaps, color=_PAL['secondary'], linewidth=1.8, marker='o', markersize=3)
                    ax2.axhline(y=20.0, color=_PAL['threshold'], linestyle='--', linewidth=1.2, alpha=0.8, label='Max gap filter (20 AA)')
                    ax2.set_ylabel('Max uncleavable gap (AA)', fontsize=11)
                    ax2.set_xlabel('Iteration', fontsize=11)
                    ax2.legend(fontsize=9)
                    _style_ax(ax2, 'Iteration', 'Max gap (AA)', '')

                    fig.tight_layout()
                    fig.savefig(os.path.join(plots_dir, 'digestibility_over_iterations.png'), dpi=300, bbox_inches='tight')
                    plt.close(fig)

            # Essential-compliant best sequence plots (if any)
            if all_compositions_essential:
                sorted_iterations = sorted(all_compositions_essential.keys())
                df_comp = pd.DataFrame({it: all_compositions_essential[it] for it in sorted_iterations}).T
                df_comp = df_comp.sort_index()

                metrics_to_plot = {it: best_seq_metrics_essential[it] for it in sorted_iterations if it in best_seq_metrics_essential}
                if metrics_to_plot:
                    metrics_df = pd.DataFrame(metrics_to_plot)
                    metrics_df = metrics_df[sorted(metrics_df.columns)]

                    if enable_heatmaps:
                        plot_composite_heatmap(df_comp.T,
                                               metrics_df,
                                               'Amino Acid Composition per Iteration (Best Essential-Compliant Sequence)',
                                               'best_seq_aa_composition_heatmap_essential.png')

                        target_df = pd.DataFrame(TARGET_FREQ, index=[0])
                        target_df, df_comp_aligned = target_df.align(df_comp, axis=1, copy=False, fill_value=0)
                        abs_diff_df = df_comp_aligned.subtract(target_df.iloc[0], axis=1)

                        plot_composite_heatmap(abs_diff_df.T,
                                               metrics_df,
                                               'Absolute Difference from Target AA Composition (Best Essential-Compliant Sequence)',
                                               'best_seq_aa_composition_abs_difference_heatmap_essential.png',
                                               main_cmap='coolwarm',
                                               center_main=0)

                        target_series = target_df.iloc[0]
                        safe_target = target_series.replace(0, 1e-9)
                        rel_diff_df = (df_comp_aligned.subtract(target_series, axis=1)).divide(safe_target, axis=1) * 100

                        plot_composite_heatmap(rel_diff_df.T,
                                               metrics_df,
                                               'Relative Difference from Target AA Composition (%) (Best Essential-Compliant Sequence)',
                                               'best_seq_aa_composition_rel_difference_heatmap_essential.png',
                                               main_cmap='coolwarm',
                                               center_main=0)

                    overall_best_iter = max(best_seq_metrics_essential.keys(),
                                            key=lambda k: best_seq_metrics_essential[k]['reward'] if not np.isnan(best_seq_metrics_essential[k]['reward']) else -np.inf)
                    overall_best_composition = all_compositions_essential[overall_best_iter]
                    best_seq_length = best_seq_metrics_essential[overall_best_iter]['length']
                    best_seq_comp_score = best_seq_metrics_essential[overall_best_iter].get('comp_score', float('nan'))
                    best_seq_comp_score_str = f"{best_seq_comp_score:.4f}" if not np.isnan(best_seq_comp_score) else "N/A"
                    aa_order = list(TARGET_FREQ.keys())

                    target_counts = {aa: int(round(TARGET_FREQ[aa] * best_seq_length)) for aa in TARGET_FREQ}
                    best_counts = {aa: int(round(overall_best_composition.get(aa, 0) * best_seq_length)) for aa in TARGET_FREQ}
                    fig, axes = plt.subplots(3, 1, figsize=(16, 16), sharex=True)

                    draw_count_comparison(
                        axes,
                        aa_order,
                        target_counts,
                        best_counts,
                        best_seq_length,
                        best_seq_comp_score_str,
                        'Amino Acid Counts: Best Essential-Compliant vs Target',
                    )

                    plt.tight_layout()
                    plt.savefig(os.path.join(plots_dir, 'best_seq_count_comparison_essential.png'), dpi=300, bbox_inches='tight')
                    plt.close()


    else:
        if enable_heatmaps:
            print(f"Warning: No 'summary_metrics_iteration_*.json' files found in {metrics_dir}. Skipping heatmaps for best sequences.")

    if diversity_records:
        div_df = pd.DataFrame(diversity_records)
        distance_field = 'avg_identity_distance' if 'avg_identity_distance' in div_df.columns else 'avg_levenshtein_distance'
        # keep backward compatibility if historical runs lack the new identity stats
        identity_field = 'avg_identity' if 'avg_identity' in div_df.columns else None
        diversity_specs = [
            (distance_field, 'Average Identity Distance', 'Average Pairwise Distance per Iteration', 'avg_identity_distance_vs_iteration.png'),
            ('num_sequences', 'Sequences Logged', 'Sequences per Iteration', 'num_sequences_vs_iteration.png'),
        ]
        if identity_field:
            diversity_specs.append((identity_field, 'Average Identity', 'Average Pairwise Identity per Iteration', 'avg_identity_vs_iteration.png'))

        for metric, ylabel, title, filename in diversity_specs:
            metric_series = div_df[metric]
            if metric_series.isna().all():
                continue
            fig, ax = plt.subplots(figsize=(10, 4.5))
            if div_df['group'].nunique() > 1:
                for grp in sorted(div_df['group'].unique()):
                    grp_df = div_df[div_df['group'] == grp].sort_values('iteration')
                    color = _GROUP_PALETTE.get(grp, _PAL['primary'])
                    ax.plot(grp_df['iteration'], grp_df[metric], marker='o', markersize=4.5,
                            linewidth=1.8, color=color, label=grp.replace('_', ' ').capitalize())
                ax.legend(title='Group', title_fontsize=9)
            else:
                ax.plot(div_df.sort_values('iteration')['iteration'],
                        div_df.sort_values('iteration')[metric],
                        marker='o', markersize=4.5, linewidth=1.8, color=_PAL['primary'])
            
            unique_iters = sorted(div_df['iteration'].unique())
            if len(unique_iters) > 1:
                ax.set_xticks(unique_iters)
                ax.set_xticklabels([str(it) if idx % 5 == 0 else '' for idx, it in enumerate(unique_iters)])
            
            _style_ax(ax, 'Iteration', ylabel, title)
            fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, filename))
            plt.close(fig)



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Generate summary plots for a RewardProt run")
    parser.add_argument("--run_id", required=True, help="Run ID directory under experiments/")
    parser.add_argument("--experiment_root", type=str, default="experiments", help="Base directory for experiment runs")
    parser.add_argument("--target_freq_path", type=str, required=True, help="Path to target frequencies JSON")
    args = parser.parse_args()
    if args.target_freq_path:
        configure_target_frequencies(args.target_freq_path)
    run_dir = os.path.join(args.experiment_root, args.run_id)
    plot_summary(run_dir)