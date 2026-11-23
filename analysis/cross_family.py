"""Resampling across detector families, by anomaly type and by
injection recipe (no model fitting; reads the per-trial archives only).

    python -m analysis.cross_family                            # all parts
    python -m analysis.cross_family table variance bandwidth   # selected parts

Writes tables/cross_family/*.csv and the LaTeX tables of tables/latex/. AUPRC x100; gains
are paired by split, averaged within dataset, then equally over datasets;
intervals are analysis/stats.py bootstrap (datasets, then splits; 20,000 replicates).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

from analysis.stats import bootstrap, BOOTSTRAPS
from engine import plan
from engine.launcher import CACHE_DIR, DATA_DIR, ROOT

ARCHIVE = ROOT / 'results'
OUT = ROOT / 'tables/cross_family'
LATEX = ROOT / 'tables/latex'
INJECTED = plan.INJECTED_LEGACY + plan.INJECTED_NEW
PANELS = {'organic': plan.ORGANIC, 'injected': INJECTED, 'all': plan.CORE}
ARM = {'as_published': 'none', 'smote_phi': 'smote', 'smote_h': 'smote',
       'adasyn_phi': 'adasyn', 'adasyn_h': 'adasyn', 'sffs_island_view': 'island',
       'mgs_phi': 'mgs', 'mgs_k5_phi': 'mgs_k5', 'mgs_h': 'mgs', 'mgs_k5_h': 'mgs_k5',
       'mrq_star_view': 'mrq'}
ARMS = ('none', 'weight_only', 'ros', 'rose', 'smote', 'mgs', 'mgs_k5', 'adasyn', 'island', 'godm', 'rose_x', 'mrq')
MGS = ('mgs', 'mgs_k5')        # added after the selection analysis; K = 19 (primary) and K = 5
MRQ = ('mrq',)                 # added last: UniGAD MRQ star views (order mrq); contrasts vs ROS and island views
# name, family, reference arm, learner id, result folders
DETECTORS = [
    ('TFM4GAD', 'in-context', 'none', 'tfm4gad',
     ('results_rebuttal_tfm4gad', 'results_rebuttal_tfm4gad_resampling')),
    ('TabPFN on Phi', 'in-context', 'none', 'tabpfn_phi', ('results_rebuttal_tabpfn_phi',
                                                            'results_rebuttal_tabpfn_phi_mgs',
                                                            'results_rebuttal_tabpfn_phi_mrq')),
    ('RFGraph tuned', 'tree', 'weight_only', 'rf_graph_tuned',
     ('results_rebuttal_tuned_trees', 'results_rebuttal_tuned_trees_smote')),
    ('XGBGraph tuned', 'tree', 'weight_only', 'xgb_graph_tuned',
     ('results_rebuttal_tuned_trees', 'results_rebuttal_tuned_trees_smote')),
    ('RFGraph default', 'tree', 'weight_only', 'rf_graph',
     ('results', 'results_adasyn', 'results_v3', 'results_rebuttal_rose_blocks',
      'results_rebuttal_mgs', 'results_rebuttal_mrq')),
    ('XGBGraph default', 'tree', 'weight_only', 'xgb_graph',
     ('results', 'results_adasyn', 'results_rebuttal_rose_blocks', 'results_rebuttal_mgs',
      'results_rebuttal_mrq')),
    ('SpaceGNN', 'gnn', 'weight_only', 'spacegnn', ('results_rebuttal_spacegnn_resampling',
                                                         'results_rebuttal_input_rose_spacegnn',
                                                         'results_rebuttal_mgs_spacegnn')),
    ('GHRN', 'gnn', 'weight_only', 'ghrn', ('results_rebuttal_ghrn_resampling',
                                                 'results_rebuttal_input_rose_ghrn',
                                                 'results_rebuttal_mgs_ghrn', 'results_rebuttal_mrq_ghrn')),
    ('BWGNN', 'gnn', 'weight_only', 'bwgnn', ('results_bwgnn_rq1', 'results_rebuttal_input_rose_bwgnn',
                                             'results_rebuttal_mgs_bwgnn', 'results_rebuttal_mrq_bwgnn')),
    ('GATv2', 'gnn', 'weight_only', 'gatv2', ('results_gatv2_rq1', 'results_rebuttal_input_rose_gatv2',
                                             'results_rebuttal_mgs_gatv2', 'results_rebuttal_mrq_gatv2')),
]


def load():
    frames = []
    for name, family, ref, learner, folders in DETECTORS:
        for folder in folders:
            path = ARCHIVE / folder / 'trials.csv'
            if not path.exists():
                continue
            t = pd.read_csv(path, low_memory=False)
            t = t[t.learner.eq(learner) & t.protocol.eq('P0') & t.k_pos.eq(20)
                  & t.dataset.isin(plan.CORE) & t.status.eq('ok')]
            if 'evaluation_scope' in t:
                t = t[t.evaluation_scope.fillna('test').eq('test')]
            if learner in ('xgb_graph', 'rf_graph'):
                t = t[t.representation.eq('phi') & t.alpha.isna()]
            t = t.assign(detector=name, family=family, ref=ref, folder=folder,
                         arm=t.arm.replace(ARM))
            frames.append(t[t.arm.isin(ARMS)])
    rows = pd.concat(frames, ignore_index=True)
    dup = rows.duplicated(['detector', 'arm', 'dataset', 'seed'], keep=False)
    if dup.any():
        raise ValueError('duplicate cells:\n' + rows[dup][['key', 'folder']].head().to_string())
    return rows


def contrast(pairs):
    """pairs: dataset, seed, absolute, baseline (x100). One row of statistics."""
    pairs = pairs.assign(delta=pairs.absolute - pairs.baseline)
    means = pairs.groupby('dataset')[['absolute', 'baseline', 'delta']].mean()
    lo, hi = bootstrap(pairs, 'delta')
    return dict(absolute=means.absolute.mean(), baseline=means.baseline.mean(),
                delta=means.delta.mean(), lo=lo, hi=hi, wins=int((means.delta > 0).sum()),
                n_datasets=len(means), n_trials=len(pairs))


def table(rows):
    out = []
    for name, family, ref, _, _ in DETECTORS:
        d = rows[rows.detector.eq(name)]
        wide = d.pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
        for base, arms in (('weight_only', ARMS), ('none', ARMS), ('rose', MGS), ('smote', MGS),
                           ('ros', MRQ), ('island', MRQ)):
            for arm in arms:
                if arm == base or arm not in wide or base not in wide:
                    continue
                p = wide[[arm, base]].dropna().reset_index().rename(
                    columns={arm: 'absolute', base: 'baseline'})
                for panel, datasets in PANELS.items():
                    q = p[p.dataset.isin(datasets)]
                    complete = (set(q.dataset) == set(datasets)
                                and q.groupby('dataset').seed.nunique().min() >= 9)
                    if complete:
                        out.append(dict(detector=name, family=family, arm=arm, reference=base,
                                        primary=base == ref, panel=panel, **contrast(q)))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'contrasts.csv', index=False)
    show = out[out.primary & out.panel.ne('all')].copy()
    show['cell'] = [f"{r.delta:+.2f}{'*' if r.lo > 0 or r.hi < 0 else ' '}" for r in show.itertuples()]
    order = [d[0] for d in DETECTORS]
    print('\n== Gain over each detector\'s reference (CW; NR for in-context). * = interval excludes 0')
    print(show.pivot(index='detector', columns=['panel', 'arm'], values='cell')
          .reindex(order).reindex(columns=[(p, a) for p in ('organic', 'injected') for a in ARMS
                                           if (p, a) in set(zip(show.panel, show.arm))])
          .fillna('').to_string())
    base = (out[out.primary & out.panel.ne('all')].groupby(['detector', 'panel']).baseline.first()
            .unstack().reindex(order))
    print('\n== Reference AUPRC\n' + base.round(1).to_string())
    return out


LABEL = {'TFM4GAD': 'TFM4GAD', 'TabPFN on Phi': r'TabPFN on $\Phi$',
         'RFGraph tuned': r'\textsc{RFGraph}, tuned', 'XGBGraph tuned': r'\textsc{XGBGraph}, tuned',
         'RFGraph default': r'\textsc{RFGraph}, default', 'XGBGraph default': r'\textsc{XGBGraph}, default',
         'SpaceGNN': 'SpaceGNN', 'GHRN': 'GHRN', 'BWGNN': 'BWGNN', 'GATv2': 'GATv2'}
FAMILY = {'in-context': r'Tabular foundation model, labelled rows in context (gains over the unresampled context)',
          'tree': r'Tree ensembles on $\Phi$ (gains over class weighting)',
          'gnn': r'Graph neural networks, samplers on the hidden representation (gains over class weighting)'}
COLS = {'none': 'Unw.', 'ros': 'ROS', 'rose': 'ROSE', 'smote': 'SMOTE', 'mgs': 'MGS', 'adasyn': 'ADASYN', 'rose_x': r'\shortstack{ROSE\\on $X$}',
        'island': 'Views', 'godm': 'GODM'}


def tex_table(out, arms, path, caption, label, place='t', stacked=False):
    """Reference AUPRC and paired gains per panel; bold = interval excludes zero.
    stacked: the injected panel under the organic one, at full text size."""
    cell = {(r.detector, r.panel, r.arm): r for r in out[out.primary].itertuples()}
    head = ' & '.join(COLS[a] for a in arms)

    def cells(name, panel):
        any_cell = next((cell[k] for k in cell if k[0] == name and k[1] == panel), None)
        row = [f'${any_cell.baseline:.1f}$' if any_cell else '---']
        for arm in arms:
            r = cell.get((name, panel, arm))
            if r is None:
                row.append('---')
            else:
                v = f'{r.delta:+.2f}'
                row.append(r'$\mathbf{' + v + '}$' if r.lo > 0 or r.hi < 0 else f'${v}$')
        return row

    lines = [r'\begin{table}[' + place + ']', r'\centering\small', r'\setlength{\tabcolsep}{3.2pt}',
             r'\caption{' + caption + '}', r'\label{' + label + '}']
    if stacked:
        n = len(arms) + 2
        lines += [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r' * (n - 1) + r'@{}}\toprule',
                  f'Detector & Ref. & {head}' + r'\\']
        for panel, title in (('organic', 'Organic panel (8 datasets)'),
                             ('injected', 'Injected panel (9 datasets)')):
            lines += [r'\midrule', r'\multicolumn{%d}{c}{\textbf{%s}}\\' % (n, title)]
            for family, ftitle in FAMILY.items():
                lines += [r'\addlinespace[2pt]', r'\multicolumn{%d}{@{}l}{\emph{%s}}\\' % (n, ftitle)]
                lines += [' & '.join([LABEL[name]] + cells(name, panel)) + r'\\'
                          for name, fam, _, _, _ in DETECTORS if fam == family]
        lines += [r'\bottomrule\end{tabular*}', r'\end{table}']
    else:
        lines += [r'\begin{adjustbox}{max width=\linewidth}',
                  r'\begin{tabular}{l' + ('r' + 'r' * len(arms)) * 2 + r'}\toprule',
                  r'& \multicolumn{%d}{c}{Organic (8)} & \multicolumn{%d}{c}{Injected (9)}\\' % ((len(arms) + 1,) * 2),
                  r'\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}' % (len(arms) + 2, len(arms) + 3, 2 * len(arms) + 3),
                  f'Detector & Ref. & {head} & Ref. & {head}' + r'\\']
        for family, title in FAMILY.items():
            lines += [r'\midrule', r'\multicolumn{%d}{l}{\emph{%s}}\\' % (2 * len(arms) + 3, title)]
            lines += [' & '.join([LABEL[name]] + cells(name, 'organic') + cells(name, 'injected')) + r'\\'
                      for name, fam, _, _, _ in DETECTORS if fam == family]
        lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    Path(path).write_text('% Generated by analysis/cross_family.py\n' + '\n'.join(lines) + '\n')


def figure(types, contrasts):
    """ROSE gain per detector: organic panel, then injected anomalies by type."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink, muted, grid, blue = '#0b0b0b', '#52514e', '#d9d8d3', '#2a78d6'
    names = [d[0] for d in DETECTORS][::-1]
    breaks = [3.5, 7.5]                               # between families (bottom-up order)
    panels = [('Organic benchmarks (8)', contrasts[contrasts.primary & contrasts.arm.eq('rose') & contrasts.panel.eq('organic')]),
              ('Injected: attribute-swap anomalies', types[types.arm.eq('rose') & types.type.eq('contextual')]),
              ('Injected: clique anomalies', types[types.arm.eq('rose') & types.type.eq('structural')])]
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': muted,
                         'axes.linewidth': 0.6, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    for ax, (title, d) in zip(axes, panels):
        d = d.set_index('detector')
        for i, n in enumerate(names):
            if n not in d.index:
                continue
            r = d.loc[n]
            solid = r.lo > 0 or r.hi < 0
            ax.plot([r.lo, r.hi], [i, i], color=blue, lw=1.6, solid_capstyle='round')
            ax.plot(r.delta, i, 'o', ms=5.5, mfc=blue if solid else 'white', mec=blue, mew=1.4, zorder=3)
        ax.axvline(0, color=ink, lw=0.7)
        for b in breaks:
            ax.axhline(b, color=grid, lw=0.6)
        ax.set_title(title, fontsize=8, color=ink)
        ax.set_xlabel('ROSE gain (AUPRC points)', color=muted)
        ax.grid(axis='x', color=grid, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([n.replace('Phi', r'$\Phi$') for n in names], color=ink)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(LATEX / 'cross_family_rose.pdf')
    fig.savefig(OUT / 'cross_family_rose.png', dpi=200)


def variance(rows):
    """Split vs strategy shares of within-dataset AUPRC variation, organic panel
    (the decomposition of Appendix `sec:statistics`), over the arms every
    detector has: its reference, ROS and ROSE, plus unweighted training and
    SMOTE where they exist."""
    out = []
    for name, _, ref, _, _ in DETECTORS:
        d = rows[rows.detector.eq(name) & rows.dataset.isin(plan.ORGANIC)
                 & rows.arm.isin(['weight_only', 'none', 'ros', 'rose', 'smote'])]
        for ds, g in d.groupby('dataset'):
            x = g.pivot(index='seed', columns='arm', values='AUPRC').dropna(axis=1, how='all').dropna()
            tot = ((x - x.values.mean()) ** 2).values.sum()
            split = x.shape[1] * ((x.mean(axis=1) - x.values.mean()) ** 2).sum()
            strat = x.shape[0] * ((x.mean(axis=0) - x.values.mean()) ** 2).sum()
            out.append(dict(detector=name, dataset=ds, n_strategies=x.shape[1], n_splits=x.shape[0],
                            split=100 * split / tot, strategy=100 * strat / tot,
                            split_sd=100 * x.mean(axis=1).std(ddof=1),
                            strategy_range=100 * (x.mean(axis=0).max() - x.mean(axis=0).min())))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'variance.csv', index=False)
    print('\n== Organic panel: mean within-dataset share of AUPRC variation (%)')
    print(out.groupby('detector')[['n_strategies', 'split', 'strategy', 'split_sd', 'strategy_range']].mean()
          .reindex([d[0] for d in DETECTORS]).round(0).to_string())
    return out


# ---- anomaly types --------------------------------------------------------
MAT = {'cora': 'cora', 'citeseer': 'citeseer', 'pubmed': 'pubmed',
       'blogcatalog': 'BlogCatalog', 'flickr': 'Flickr'}


def type_masks(ds):
    """(labels, structural, contextual): CoLA files, or the replayed injection seed."""
    import dgl
    import scipy.io as sio
    lab = dgl.load_graphs(str(DATA_DIR / ds.replace('_', '-')))[0][0].ndata['label'].numpy()
    if ds in MAT:
        m = sio.loadmat(DATA_DIR / 'raw_mat' / (MAT[ds] + '.mat'))
        s = m['str_anomaly_label'].ravel().astype(bool)
        a = m['attr_anomaly_label'].ravel().astype(bool)
    else:
        n = len(lab)
        n_struct = (int(round(0.05 * n)) // 2 // 15) * 15
        s = np.zeros(n, bool)
        s[np.random.RandomState(3407).permutation(n)[:n_struct]] = True
        a = (lab == 1) & ~s
    assert ((s | a) == (lab == 1)).all() and not (s & a).any(), ds
    return lab, s, a


def typed_ap(y, masks, scores):
    out = {}
    for name, m in masks.items():
        keep = (y == 0) | m
        out[name] = 100 * ap(m[keep], scores[keep])
    return out


def by_type(rows):
    typed = [d for d in INJECTED if d != 'acm']          # ACM ships no type labels
    recs = []
    for ds in typed:
        lab, s, a = type_masks(ds)
        sel = rows[rows.dataset.eq(ds) & rows.arm.isin(['none', 'weight_only', 'rose', 'ros', 'smote', 'rose_x', *MGS,
                                                  'island', *MRQ])]
        for r in sel.itertuples():
            split = np.load(CACHE_DIR / 'splits' / f"{ds.replace('_', '-')}__limited__k20__n80__s{r.seed}.npz")
            te = split['test_node_ids']
            f = ARCHIVE / r.folder / 'predictions' / (r.key + '.npz')
            if not f.exists():
                continue
            sc = np.load(f)['scores']
            assert len(sc) == len(te), r.key
            recs.append(dict(detector=r.detector, ref=r.ref, arm=r.arm, dataset=ds, seed=r.seed,
                             **typed_ap(lab[te], {'contextual': a[te], 'structural': s[te]}, sc)))
    t = pd.DataFrame(recs)
    out = []
    for (name, ref), d in t.groupby(['detector', 'ref']):
        for arm, base in (('rose', ref), ('ros', ref), ('smote', ref), ('rose_x', ref), ('rose', 'ros'),
                          *[(m, b) for m in MGS for b in (ref, 'rose', 'smote')],
                          *[(m, b) for m in MRQ for b in (ref, 'ros', 'island')]):
            for kind in ('contextual', 'structural'):
                wide = d.pivot(index=['dataset', 'seed'], columns='arm', values=kind)
                if arm not in wide or base not in wide:
                    continue
                p = wide[[arm, base]].dropna().reset_index().rename(
                    columns={arm: 'absolute', base: 'baseline'})
                if p.dataset.nunique() == len(typed) and p.groupby('dataset').seed.nunique().min() >= 9:
                    out.append(dict(detector=name, arm=arm if base == ref else f'{arm}_vs_{base}',
                                    reference=base, type=kind, **contrast(p)))
    t.to_csv(OUT / 'by_type_trials.csv', index=False)
    out = pd.DataFrame(out)
    per = (t[t.arm.isin(['rose'])].merge(
        t.assign(arm_ref=t.arm)[t.arm.eq(t.ref)][['detector', 'dataset', 'seed', 'contextual', 'structural']],
        on=['detector', 'dataset', 'seed'], suffixes=('', '_ref')))
    per = per.assign(d_contextual=per.contextual - per.contextual_ref, d_structural=per.structural - per.structural_ref)
    per.groupby(['detector', 'dataset'])[['contextual_ref', 'd_contextual', 'structural_ref', 'd_structural']].mean().to_csv(
        OUT / 'by_type_per_dataset.csv')
    out.to_csv(OUT / 'by_type.csv', index=False)
    out['cell'] = [f"{r.delta:+.2f} [{r.lo:+.2f},{r.hi:+.2f}] ({r.wins}/{r.n_datasets})"
                   for r in out.itertuples()]
    print('\n== Gain over the reference by injected anomaly type (8 typed benchmarks)')
    print(out.pivot(index=['detector', 'arm'], columns='type', values='cell')
          .reindex([d[0] for d in DETECTORS], level=0).to_string())
    print(out[out.arm.eq('rose')].pivot(index='detector', columns='type', values='baseline')
          .reindex([d[0] for d in DETECTORS]).round(1).to_string())
    return out


# ---- two injection recipes on the same graphs --------------------------------
SUPPORTS = ('amazon-photo', 'amazon-computers', 'coauthor-cs')
HOSTS = ('weibo', 'yelp', 'questions', 'reddit', 'fdcompcn', 'tolokers')
# learner, reference arm, representation tag, result folders searched in order
RECIPE_LEARNERS = [
    ('xgb_graph', 'weight_only', 'phi', ('results_rebuttal_inject_recipe', 'results_rebuttal_inject_recipe_hosts',
                                         'results_rebuttal_inject_organic')),
    ('rf_graph', 'weight_only', 'phi', ('results_rebuttal_inject_recipe', 'results_rebuttal_inject_recipe_hosts',
                                        'results_rebuttal_inject_organic')),
    ('tabpfn_phi', 'none', 'phi', ('results_rebuttal_tabpfn_phi_recipe', 'results_rebuttal_tabpfn_phi_recipe_hosts')),
    ('bwgnn', 'weight_only', 'bwgnn_h', ('results_rebuttal_bwgnn_recipe',)),
]
RECIPE_NAME = {'xgb_graph': r'\textsc{XGBGraph}', 'rf_graph': r'\textsc{RFGraph}',
               'tabpfn_phi': r'TabPFN on $\Phi$', 'bwgnn': 'BWGNN'}


def recipe():
    import dgl
    sets = []                                   # (graph, recipe, realisation file)
    for base in SUPPORTS:
        sets += [(base, 'standard', f'{base}_dom{s}') for s in (3408, 3409)]
        sets += [(base, 'preserving', f'{base}_dn{s}') for s in (3407, 3408, 3409)]
    for host in HOSTS:
        for s in (3407, 3408, 3409):
            sets += [(host, 'standard', f'{host}_injsym{s}'), (host, 'preserving', f'{host}_injsymdn{s}')]

    def scores(learner, tag, folders, ds, arm, seed):
        for folder in folders:
            f = ARCHIVE / folder / 'predictions' / f'P0__{ds}__{learner}__{arm}__k20__aNone__{tag}__s{seed}.npz'
            if f.exists():
                return np.load(f)['scores']
        return None

    recs = []
    for graph, rec, ds in sets:
        g = dgl.load_graphs(str(DATA_DIR / ds))[0][0]
        lab = g.ndata['label'].numpy()
        masks = {'contextual': g.ndata['attr_anomaly_label'].numpy().astype(bool),
                 'structural': g.ndata['str_anomaly_label'].numpy().astype(bool)}
        norm = np.linalg.norm(g.ndata['feature'].numpy(), axis=1)
        deg = g.in_degrees().numpy().astype(float)
        for seed in range(10):
            te = np.load(CACHE_DIR / 'splits' / f'{ds}__limited__k20__n80__s{seed}.npz')['test_node_ids']
            y = lab[te]
            m = {k: v[te] for k, v in masks.items()}
            keep = (y == 0) | m['contextual']
            prev = m['contextual'][keep].mean()
            lift = max(ap(m['contextual'][keep], norm[te][keep]),
                       ap(m['contextual'][keep], -norm[te][keep])) / prev
            keep = (y == 0) | m['structural']
            dlift = ap(m['structural'][keep], deg[te][keep]) / m['structural'][keep].mean()
            for learner, ref, tag, folders in RECIPE_LEARNERS:
                sc = {a: scores(learner, tag, folders, ds, a, seed) for a in (ref, 'rose', 'none')}
                if sc[ref] is None or sc['rose'] is None:
                    continue
                r = dict(graph=graph, recipe=rec, realisation=ds, seed=seed, learner=learner,
                         norm_lift=lift, degree_lift=dlift, prevalence=100 * prev)
                for arm, name in ((ref, 'ref'), ('rose', 'rose'), ('none', 'none')):
                    if sc[arm] is not None:
                        r[f'all_{name}'] = 100 * ap(y, sc[arm])
                        r.update({f'{k}_{name}': v for k, v in typed_ap(y, m, sc[arm]).items()})
                recs.append(r)
    t = pd.DataFrame(recs)
    for kind in ('contextual', 'structural', 'all'):
        t[f'd_{kind}'] = t[f'{kind}_rose'] - t[f'{kind}_ref']
        t[f'd_{kind}_none'] = t[f'{kind}_rose'] - t[f'{kind}_none']
    t.to_csv(OUT / 'recipe_trials.csv', index=False)
    rng = np.random.default_rng(3407)

    def boot(d, col):                           # graphs -> realisations -> splits
        arr = {g: [x[col].to_numpy() for _, x in gg.groupby('realisation')] for g, gg in d.groupby('graph')}
        names = list(arr)
        est = np.mean([np.mean([v.mean() for v in arr[g]]) for g in names])
        sims = [np.mean([np.mean([rng.choice(arr[g][i], len(arr[g][i])).mean()
                                  for i in rng.integers(len(arr[g]), size=len(arr[g]))])
                         for g in rng.choice(names, len(names))]) for _ in range(5000)]
        return (est, *np.percentile(sims, [2.5, 97.5]))

    out = []
    for gname, graphs in (('supports', SUPPORTS), ('hosts', HOSTS), ('all', SUPPORTS + HOSTS)):
        for learner, ref, _, _ in RECIPE_LEARNERS:
            for rec in ('standard', 'preserving'):
                d = t[t.graph.isin(graphs) & t.learner.eq(learner) & t.recipe.eq(rec)]
                complete = (d.graph.nunique() == len(graphs)
                            and d.groupby('realisation').seed.nunique().min() == 10
                            and d.groupby('graph').realisation.nunique().min() >= 2)
                if d.empty or not complete:
                    continue
                per = d.groupby(['graph', 'realisation']).mean(numeric_only=True).groupby('graph').mean()
                r = dict(group=gname, learner=learner, reference=ref, recipe=rec, n_graphs=len(per),
                         norm_lift=per.norm_lift.mean(), degree_lift=per.degree_lift.mean(),
                         prevalence=per.prevalence.mean(), ref_contextual=per.contextual_ref.mean(),
                         ref_structural=per.structural_ref.mean())
                for col in ('d_contextual', 'd_structural', 'd_all', 'd_contextual_none', 'd_all_none'):
                    if d[col].notna().all():
                        r[col], r[col + '_lo'], r[col + '_hi'] = boot(d, col)
                out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'recipe.csv', index=False)
    per = t.groupby(['learner', 'graph', 'recipe'])[
        ['norm_lift', 'degree_lift', 'contextual_ref', 'd_contextual', 'structural_ref', 'd_structural', 'd_all']].mean()
    per.to_csv(OUT / 'recipe_per_graph.csv')
    show = out.copy()
    for col in ('d_contextual', 'd_structural', 'd_all', 'd_all_none'):
        show[col] = [f'{e:+.2f} [{lo:+.2f},{hi:+.2f}]' if e == e else '' for e, lo, hi in
                     zip(out[col], out[col + '_lo'], out[col + '_hi'])]
    print('\n== ROSE gain over the reference under two injection recipes on the same graphs')
    print(show[['group', 'learner', 'recipe', 'n_graphs', 'norm_lift', 'degree_lift', 'prevalence',
                'ref_contextual', 'd_contextual', 'ref_structural', 'd_structural', 'd_all', 'd_all_none']]
          .round(2).to_string(index=False))
    print(per.round(2).to_string())
    diff = recipe_difference(t, rng)
    lad = pd.read_csv(OUT / 'ladder.csv') if (OUT / 'ladder.csv').exists() else None
    recipe_tex(out, diff, lad)
    recipe_appendix_tex(out)
    per_graph_tex(per.reset_index())
    return out


def recipe_difference(t, rng):
    """Standard minus preserving, per graph group and learner (graphs, then each
    recipe's realisations, then splits)."""
    out = []
    for gname, graphs in (('supports', SUPPORTS), ('hosts', HOSTS), ('all', SUPPORTS + HOSTS)):
        for learner in t.learner.unique():
            d = t[t.graph.isin(graphs) & t.learner.eq(learner)]
            if d.graph.nunique() != len(graphs) or d.groupby(['graph', 'recipe']).ngroups != 2 * len(graphs):
                continue
            for col in ('d_contextual', 'd_structural', 'd_all', 'd_all_none', 'contextual_ref'):
                if d[col].isna().any():
                    continue
                arr = {g: {r: [x[col].to_numpy() for _, x in gr.groupby('realisation')]
                           for r, gr in gg.groupby('recipe')} for g, gg in d.groupby('graph')}

                def stat(pick):
                    return np.mean([np.mean([pick(v) for v in arr[g]['standard']])
                                    - np.mean([pick(v) for v in arr[g]['preserving']]) for g in pick.graphs])

                def one(resample):
                    vals = []
                    for g in (rng.choice(list(arr), len(arr)) if resample else list(arr)):
                        side = []
                        for r in ('standard', 'preserving'):
                            reals = arr[g][r]
                            idx = rng.integers(len(reals), size=len(reals)) if resample else range(len(reals))
                            side.append(np.mean([(rng.choice(reals[i], len(reals[i])) if resample else reals[i]).mean()
                                                 for i in idx]))
                        vals.append(side[0] - side[1])
                    return np.mean(vals)
                sims = [one(True) for _ in range(5000)]
                out.append(dict(group=gname, learner=learner, quantity=col, difference=one(False),
                                lo=np.percentile(sims, 2.5), hi=np.percentile(sims, 97.5)))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'recipe_difference.csv', index=False)
    out['cell'] = [f'{r.difference:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]' for r in out.itertuples()]
    print('\n== Standard minus preserving recipe')
    print(out.pivot(index=['group', 'learner'], columns='quantity', values='cell').to_string())
    return out


LADDER_LEARNERS = [('xgb_graph', 'weight_only', 'phi', ('results_rebuttal_inject_kladder', 'results_rebuttal_inject_recipe',
                                                         'results_rebuttal_inject_recipe_hosts')),
                   ('rf_graph', 'weight_only', 'phi', ('results_rebuttal_inject_kladder', 'results_rebuttal_inject_recipe',
                                                        'results_rebuttal_inject_recipe_hosts')),
                   ('bwgnn', 'weight_only', 'bwgnn_h', ('results_rebuttal_bwgnn_kladder', 'results_rebuttal_bwgnn_recipe'))]


def ladder():
    """The standard recipe with k = 1, 2, 5, 15, 50 candidates per attribute swap:
    norm lift, reference skill and ROSE gain on the swaps, nine graphs, the two
    realisations (seeds 3408, 3409) that share cliques and swap targets across k."""
    import dgl
    recs = []
    for k in (1, 2, 5, 15, 50):
        for seed in (3408, 3409):
            for graph in SUPPORTS + HOSTS:
                ds = (f'{graph}_dom{seed}' if k == 50 else f'{graph}_domk{k}s{seed}') if graph in SUPPORTS else \
                     (f'{graph}_injsym{seed}' if k == 50 else f'{graph}_injsymk{k}s{seed}')
                if not (DATA_DIR / ds).exists():
                    continue
                g = dgl.load_graphs(str(DATA_DIR / ds))[0][0]
                lab = g.ndata['label'].numpy()
                ctx = g.ndata['attr_anomaly_label'].numpy().astype(bool)
                st = g.ndata['str_anomaly_label'].numpy().astype(bool)
                norm = np.linalg.norm(g.ndata['feature'].numpy(), axis=1)
                for s_ in range(10):
                    te = np.load(CACHE_DIR / 'splits' / f'{ds}__limited__k20__n80__s{s_}.npz')['test_node_ids']
                    y = lab[te]
                    keep = (y == 0) | ctx[te]
                    prev = ctx[te][keep].mean()
                    lift = max(ap(ctx[te][keep], norm[te][keep]), ap(ctx[te][keep], -norm[te][keep])) / prev
                    for learner, ref, tag, folders in LADDER_LEARNERS:
                        sc = {}
                        for arm in (ref, 'rose'):
                            for folder in folders:
                                f = ARCHIVE / folder / 'predictions' / f'P0__{ds}__{learner}__{arm}__k20__aNone__{tag}__s{s_}.npz'
                                if f.exists():
                                    sc[arm] = np.load(f)['scores']
                                    break
                        if len(sc) < 2:
                            continue
                        a = {arm: typed_ap(y, {'contextual': ctx[te], 'structural': st[te]}, v) for arm, v in sc.items()}
                        recs.append(dict(k=k, graph=graph, realisation=ds, seed=s_, learner=learner, norm_lift=lift,
                                         prevalence=100 * prev, ref_contextual=a[ref]['contextual'],
                                         d_contextual=a['rose']['contextual'] - a[ref]['contextual'],
                                         d_structural=a['rose']['structural'] - a[ref]['structural'],
                                         d_all=100 * (ap(y, sc['rose']) - ap(y, sc[ref]))))
    t = pd.DataFrame(recs)
    if t.empty:
        return t
    t.to_csv(OUT / 'ladder_trials.csv', index=False)
    rng = np.random.default_rng(3407)
    out = []
    for (learner, k), d in t.groupby(['learner', 'k']):
        if d.graph.nunique() != len(SUPPORTS + HOSTS) or d.groupby('realisation').seed.nunique().min() < 10:
            continue
        arr = {g: [x.d_contextual.to_numpy() for _, x in gg.groupby('realisation')] for g, gg in d.groupby('graph')}
        names = list(arr)
        sims = [np.mean([np.mean([rng.choice(arr[g][i], len(arr[g][i])).mean()
                                  for i in rng.integers(len(arr[g]), size=len(arr[g]))])
                         for g in rng.choice(names, len(names))]) for _ in range(5000)]
        per = d.groupby(['graph', 'realisation']).mean(numeric_only=True).groupby('graph').mean()
        out.append(dict(learner=learner, k=k, n_graphs=len(per), norm_lift=per.norm_lift.mean(),
                        ref_contextual=per.ref_contextual.mean(), ref_lift=(per.ref_contextual / per.prevalence).mean(),
                        d_contextual=per.d_contextual.mean(), lo=np.percentile(sims, 2.5), hi=np.percentile(sims, 97.5),
                        d_structural=per.d_structural.mean(), d_all=per.d_all.mean()))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'ladder.csv', index=False)
    per = t.groupby(['learner', 'graph', 'k'])[['norm_lift', 'ref_contextual', 'd_contextual']].mean()
    per.to_csv(OUT / 'ladder_per_graph.csv')
    ladder_tex(per.reset_index())
    print('\n== k-ladder: standard recipe with k candidates per swap (9 graphs, 2 realisations)')
    print(out.round(2).to_string(index=False))
    from scipy.stats import spearmanr
    for learner, d in per.reset_index().groupby('learner'):
        rho = d.groupby('graph').apply(lambda x: spearmanr(x.norm_lift, x.d_contextual)[0])
        print(learner, 'within-graph Spearman(norm lift, ROSE swap gain):', rho.round(2).to_dict(),
              '| pooled', round(spearmanr(d.norm_lift, d.d_contextual)[0], 2))
    return out


GRAPH_NAME = {'amazon-photo': 'Amazon-Photo', 'amazon-computers': 'Amazon-Computers', 'coauthor-cs': 'Coauthor-CS',
              'weibo': 'Weibo', 'yelp': 'YelpChi', 'questions': 'Questions', 'reddit': 'Reddit',
              'fdcompcn': 'FDCompCN', 'tolokers': 'Tolokers'}


def _bold(v, lo, hi, digits=1):
    t = f'{v:+.{digits}f}'
    return r'$\mathbf{' + t + '}$' if lo > 0 or hi < 0 else f'${t}$'


def recipe_tex(out, diff, lad):
    """Main-text table: the candidate ladder, then the two recipes and their difference."""
    learners = [l for l, *_ in RECIPE_LEARNERS if l in set(out.learner)]
    n = 3 + 2 * len(learners)
    lines = [r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\caption{\textbf{Attribute-swap anomalies under controlled injection recipes} '
             r'(\Scarce{20}, AUPRC $\times100$, prevalence about 2.4\%). Ref.: class weighting '
             r'(unweighted for TabPFN). $\Delta$: ROSE minus reference; bold: 95\% interval '
             r'(graphs, injection realisations, splits) excludes zero. Norm lift: AUPRC of '
             r'$\lVert x\rVert$ or $-\lVert x\rVert$ alone (the larger of the two in each split), divided by '
             r'prevalence. Bag-of-words graphs: '
             r'Amazon-Photo, Amazon-Computers, Coauthor-CS; hosts: FDCompCN, Questions, Reddit, Tolokers, '
             r'Weibo, YelpChi. Ladder rows: two realisations per graph; other rows: three (two for the '
             r'standard recipe on the bag-of-words graphs).}',
             r'\label{tab:recipe}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{llr' + 'rr' * len(learners) + r'}\toprule',
             ' & & & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % RECIPE_NAME[l] for l in learners) + r'\\',
             ''.join(r'\cmidrule(lr){%d-%d}' % (4 + 2 * i, 5 + 2 * i) for i in range(len(learners))),
             r'Graphs & Recipe & Norm lift & ' + ' & '.join([r'Ref. & $\Delta$'] * len(learners)) + r'\\\midrule']
    if lad is not None and not lad.empty:
        ks = sorted(k for k, d in lad.groupby('k') if {'xgb_graph', 'rf_graph'} <= set(d.learner))
        for i, k in enumerate(ks):
            d = lad[lad.k.eq(k)].set_index('learner')
            row = ['All nine' if i == 0 else '', f'Standard, {k} candidate' + ('s' if k > 1 else ''),
                   f'${d.norm_lift.iloc[0]:.1f}\\times$']
            for l in learners:
                row += [f'${d.loc[l].ref_contextual:.1f}$', _bold(d.loc[l].d_contextual, d.loc[l].lo, d.loc[l].hi)] \
                    if l in d.index else ['---', '---']
            lines.append(' & '.join(row) + r'\\')
        lines.append(r'\addlinespace[3pt]')
    title = {'supports': 'Bag-of-words (3)', 'hosts': 'Hosts (6)'}
    name = {'standard': 'Standard (50 candidates)', 'preserving': 'Norm- and degree-preserving'}
    for group in ('supports', 'hosts'):
        for rec in ('standard', 'preserving'):
            d = out[out.group.eq(group) & out.recipe.eq(rec)].set_index('learner')
            if d.empty:
                continue
            row = [title[group] if rec == 'standard' else '', name[rec], f'${d.norm_lift.iloc[0]:.1f}\\times$']
            for l in learners:
                if l not in d.index:
                    row += ['---', '---']
                    continue
                r = d.loc[l]
                row += [f'${r.ref_contextual:.1f}$', _bold(r.d_contextual, r.d_contextual_lo, r.d_contextual_hi)]
            lines.append(' & '.join(row) + r'\\')
        dd = diff[diff.group.eq(group)].set_index(['learner', 'quantity'])
        row = ['', r'\emph{Standard $-$ preserving}', '']
        for l in learners:
            if (l, 'd_contextual') not in dd.index:
                row += ['---', '---']
                continue
            a, b = dd.loc[(l, 'contextual_ref')], dd.loc[(l, 'd_contextual')]
            row += [_bold(a.difference, a.lo, a.hi), _bold(b.difference, b.lo, b.hi)]
        lines.append(' & '.join(row) + r'\\')
        if group == 'supports':
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_recipe.tex').write_text(
        '% Generated by analysis/cross_family.py\n' + '\n'.join(lines) + '\n')


def per_graph_tex(per):
    """Appendix: per graph, the two recipes (norm lift, reference and ROSE gain on swaps)."""
    learners = [('xgb_graph', r'\textsc{XGBGraph}'), ('rf_graph', r'\textsc{RFGraph}'),
                ('tabpfn_phi', r'TabPFN on $\Phi$'), ('bwgnn', 'BWGNN')]
    learners = [l for l in learners if l[0] in set(per.learner)]
    w = per.pivot(index='graph', columns=['learner', 'recipe'])
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\caption{\textbf{Two injection recipes, per graph: attribute swaps} (\Scarce{20}, means over '
             r'realisations and splits). S: standard recipe; P: norm- and degree-preserving. Ref.: reference '
             r'AUPRC $\times100$ on the swaps; $\Delta$: ROSE minus reference.}',
             r'\label{tab:app-recipe-graphs}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{lrr' + 'rrrr' * len(learners) + r'}\toprule',
             r'& \multicolumn{2}{c}{Norm lift} & ' + ' & '.join(r'\multicolumn{4}{c}{%s}' % n for _, n in learners) + r'\\',
             r'\cmidrule(lr){2-3}' + ''.join(r'\cmidrule(lr){%d-%d}' % (4 + 4 * i, 7 + 4 * i) for i in range(len(learners))),
             r'Graph & S & P & ' + ' & '.join([r'Ref. S & $\Delta$ S & Ref. P & $\Delta$ P'] * len(learners)) + r'\\\midrule']
    for graph in SUPPORTS + HOSTS:
        row = [GRAPH_NAME[graph]] + [f"${w['norm_lift']['xgb_graph'][r][graph]:.1f}\\times$" for r in ('standard', 'preserving')]
        for l, _ in learners:
            for r in ('standard', 'preserving'):
                row += [f"${w['contextual_ref'][l][r][graph]:.1f}$", f"${w['d_contextual'][l][r][graph]:+.1f}$"]
        lines.append(' & '.join(row) + r'\\')
        if graph == SUPPORTS[-1]:
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_recipe_graphs.tex').write_text('\n'.join(lines) + '\n')


def ladder_tex(per):
    """Appendix: per graph and number of candidates, norm lift and ROSE gain on swaps."""
    ks = (1, 2, 5, 15, 50)
    blocks = [('norm_lift', 'xgb_graph', 'Norm lift', '{:.1f}'),
              ('d_contextual', 'xgb_graph', r'\textsc{XGBGraph}, $\Delta$', '{:+.1f}'),
              ('d_contextual', 'rf_graph', r'\textsc{RFGraph}, $\Delta$', '{:+.1f}'),
              ('ref_contextual', 'bwgnn', r'BWGNN, Ref.', '{:.1f}')]
    blocks = [b for b in blocks if b[1] in set(per.learner)]
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}',
             r'\caption{\textbf{Candidate ladder, per graph: attribute swaps} (\Scarce{20}, standard recipe with '
             r'$k$ candidates per swap, means over two realisations and ten splits). The realisations of a graph '
             r'share their dense groups and swap targets across $k$. $\Delta$: ROSE minus class weighting on the '
             r'swaps; Ref.: class-weighted AUPRC $\times100$ on the swaps (prevalence about 2.4\%). '
             r'BWGNN gains at most $+3.9$ on any graph and $k$.}',
             r'\label{tab:app-ladder}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{l' + 'r' * (len(ks) * len(blocks)) + r'}\toprule',
             ' & ' + ' & '.join(r'\multicolumn{%d}{c}{%s}' % (len(ks), b[2]) for b in blocks) + r'\\',
             ''.join(r'\cmidrule(lr){%d-%d}' % (2 + len(ks) * i, 1 + len(ks) * (i + 1)) for i in range(len(blocks))),
             r'Graph, $k=$ & ' + ' & '.join(' & '.join(str(k) for k in ks) for _ in blocks) + r'\\\midrule']
    for graph in SUPPORTS + HOSTS:
        row = [GRAPH_NAME[graph]]
        for col, learner, _, fmt in blocks:
            d = per[per.learner.eq(learner) & per.graph.eq(graph)].set_index('k')[col]
            row += [('$' + fmt.format(d[k]) + ('\\times' if col == 'norm_lift' else '') + '$') if k in d.index else '---' for k in ks]
        lines.append(' & '.join(row) + r'\\')
        if graph == SUPPORTS[-1]:
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_ladder.tex').write_text('\n'.join(lines) + '\n')


def tuning(rows):
    """Tuned minus default trees (class weighting), and how ROSE's gain changes."""
    out = []
    for learner in ('XGBGraph', 'RFGraph'):
        w = {k: rows[rows.detector.eq(f'{learner} {k}')].pivot(index=['dataset', 'seed'], columns='arm',
                                                               values='AUPRC') * 100 for k in ('default', 'tuned')}
        contrasts = {
            'tuned CW - default CW': (w['tuned'].weight_only, w['default'].weight_only),
            'ROSE - CW, default': (w['default'].rose, w['default'].weight_only),
            'ROSE - CW, tuned': (w['tuned'].rose, w['tuned'].weight_only),
            'change in ROSE - CW after tuning': (w['tuned'].rose - w['tuned'].weight_only,
                                                 w['default'].rose - w['default'].weight_only),
            'tuned ROSE - default ROSE': (w['tuned'].rose, w['default'].rose)}
        for name, (a, b) in contrasts.items():
            p = pd.DataFrame({'absolute': a, 'baseline': b}).dropna().reset_index()
            for panel, datasets in PANELS.items():
                out.append(dict(learner=learner, contrast=name, panel=panel,
                                **contrast(p[p.dataset.isin(datasets)])))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'tuning.csv', index=False)
    out['cell'] = [f'{r.delta:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]' for r in out.itertuples()]
    print('\n== Tuning the tree detectors')
    print(out.pivot(index=['learner', 'contrast'], columns='panel', values='cell')[['organic', 'injected', 'all']].to_string())
    return out


def _read(folder, learner=None, representation=None):
    t = pd.read_csv(ARCHIVE / folder / 'trials.csv', low_memory=False)
    t = t[t.protocol.eq('P0') & t.k_pos.eq(20) & t.dataset.isin(plan.CORE) & t.status.eq('ok')]
    if learner is not None:
        t = t[t.learner.eq(learner)]
    if representation is not None:
        t = t[t.representation.eq(representation)]
    return t


def _ci(r, digits=2):
    v = f'{r["delta"]:+.{digits}f}'
    v = r'\mathbf{' + v + '}' if r['lo'] > 0 or r['hi'] < 0 else v
    return f'${v}$ $[{r["lo"]:+.{digits}f},{r["hi"]:+.{digits}f}]$'


def _pairs(a, b, datasets):
    p = pd.DataFrame({'absolute': a, 'baseline': b}).dropna().reset_index()
    return contrast(p[p.dataset.isin(datasets)])


def extras(rows):
    """Appendix tables behind single sentences of the main text."""
    fig = LATEX
    wide = lambda t: t.pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
    typed = [d for d in INJECTED if d != 'acm']

    # (1) degree and norm columns appended to Phi
    recs, lines = [], [
        r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{\textbf{Two label-free columns appended to $\Phi$} (in-degree and $\lVert x\rVert_2$; default '
        r'detectors, \Scarce{20}). Paired differences in AUPRC points with 95\% intervals. ROSE perturbs the '
        r'two columns like any other. Swaps and cliques: the eight injected benchmarks with type labels.}',
        r'\label{tab:app-leak-columns}', r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{llllll}\toprule',
        r'Detector & Contrast & Organic (8) & Injected (9) & Swaps (8) & Cliques (8)\\\midrule']
    for learner, name in (('xgb_graph', r'\textsc{XGBGraph}'), ('rf_graph', r'\textsc{RFGraph}')):
        base = wide(rows[rows.detector.eq(('XGBGraph' if learner == 'xgb_graph' else 'RFGraph') + ' default')])
        dn_t = _read('results_rebuttal_leak_columns', learner, 'phi_dn')
        dn = wide(dn_t)
        ty = {}                                     # by-type AUPRC for both representations
        for ds in typed:
            lab, st, ctx = type_masks(ds)
            for seed in range(10):
                te = np.load(CACHE_DIR / 'splits' / f"{ds.replace('_', '-')}__limited__k20__n80__s{seed}.npz")['test_node_ids']
                for rep_, folder in (('phi', 'results'), ('phi_dn', 'results_rebuttal_leak_columns')):
                    for arm in ('weight_only', 'rose'):
                        sc = np.load(ARCHIVE / folder / 'predictions' / f'P0__{ds}__{learner}__{arm}__k20__aNone__{rep_}__s{seed}.npz')['scores']
                        for kind, v in typed_ap(lab[te], {'contextual': ctx[te], 'structural': st[te]}, sc).items():
                            ty[(kind, rep_, arm, ds, seed)] = v
        ty = pd.Series(ty).rename_axis(['kind', 'rep', 'arm', 'dataset', 'seed'])
        first = True
        for label, f in (
                (r'Class weighting: $\Phi$+2 minus $\Phi$', lambda b, d: (d['weight_only'], b['weight_only'])),
                (r'ROSE $-$ class weighting on $\Phi$', lambda b, d: (b['rose'], b['weight_only'])),
                (r'ROSE $-$ class weighting on $\Phi$+2', lambda b, d: (d['rose'], d['weight_only'])),
                (r'Change in ROSE $-$ class weighting', lambda b, d: (d['rose'] - d['weight_only'], b['rose'] - b['weight_only'])),
                (r'ROSE $-$ unweighted on $\Phi$+2', lambda b, d: (d['rose'], d['none']))):
            cells = []
            for panel in ('organic', 'injected'):
                r = _pairs(*f(base, dn), PANELS[panel])
                recs.append(dict(learner=learner, contrast=label, scope=panel, **r))
                cells.append(_ci(r))
            for kind in ('contextual', 'structural'):
                if 'unweighted' in label:
                    cells.append('---')
                    continue
                b = ty[kind]['phi'].unstack('arm')
                d = ty[kind]['phi_dn'].unstack('arm')
                r = _pairs(*f(b, {**{c: d[c] for c in d}, 'none': None}), typed)
                recs.append(dict(learner=learner, contrast=label, scope=kind, **r))
                cells.append(_ci(r))
            lines.append(' & '.join([name if first else '', label] + cells) + r'\\')
            first = False
        if learner == 'xgb_graph':
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (fig / 'table_leak_columns.tex').write_text('\n'.join(lines) + '\n')
    leak = pd.DataFrame(recs)
    leak.to_csv(OUT / 'leak_columns.csv', index=False)

    # (2) frozen encoders
    recs, lines = [], [
        r'\begin{table}[!htbp]', r'\centering\small',
        r'\caption{\textbf{ROSE on frozen GNN embeddings} (\Scarce{20}). A BWGNN or GraphSAGE encoder is trained '
        r'on the split and frozen; its head input replaces $\Phi$ for a retrained head. ROSE minus class '
        r'weighting, AUPRC points, 95\% interval. Ref.: AUPRC $\times100$ of the class-weighted head over 17 datasets.}',
        r'\label{tab:app-frozen}', r'\begin{tabular}{llrll}\toprule',
        r'Encoder & Head & Ref. & Organic (8) & Injected (9)\\\midrule']
    for enc, folder in (('BWGNN', 'results_rebuttal_bridge_bwgnn'), ('GraphSAGE', 'results_rebuttal_bridge_graphsage')):
        for head, hname in (('xgb_graph', 'XGBoost'), ('rf_graph', 'Random forest'), ('mlp_head', 'MLP')):
            w = wide(_read(folder, head))
            cells = []
            for panel in ('organic', 'injected'):
                r = _pairs(w['rose'], w['weight_only'], PANELS[panel])
                recs.append(dict(encoder=enc, head=head, panel=panel, **r))
                cells.append(_ci(r))
            ref = w['weight_only'].groupby('dataset').mean().mean()
            lines.append(f'{enc if head == "xgb_graph" else ""} & {hname} & ${ref:.1f}$ & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule\end{tabular}', r'\end{table}']
    (fig / 'table_frozen_heads.tex').write_text('\n'.join(lines) + '\n')
    pd.DataFrame(recs).to_csv(OUT / 'frozen_heads.csv', index=False)

    # (3) tree-minus-GNN margins behind the leaderboard sentence
    gnn = {'BWGNN': _read('results', 'bwgnn'), 'GraphSAGE': _read('results', 'graphsage'),
           'GHRN': _read('results_rebuttal_gnn_baselines', 'ghrn'), 'PC-GNN': _read('results_rebuttal_gnn_baselines', 'pcgnn'),
           'SpaceGNN': _read('results_rebuttal_gnn_baselines', 'spacegnn'),
           'ConsisGAD': _read('results_rebuttal_consisgad', 'consisgad')}
    trees = {k: wide(rows[rows.detector.eq(k)])['weight_only'] for k in ('RFGraph default', 'RFGraph tuned')}
    tfm = wide(rows[rows.detector.eq('TFM4GAD')])['none']
    recs, lines = [], [
        r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{\textbf{Paired margins over six GNN detectors} (\Scarce{20}, AUPRC points, 95\% interval). '
        r'Class-weighted \textsc{RFGraph} at its default and tuned configuration, and TFM4GAD, minus each GNN at '
        r'its published or default configuration. The GNNs were not tuned.}',
        r'\label{tab:app-margins}', r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{lllllll}\toprule',
        r'& \multicolumn{2}{c}{\textsc{RFGraph}, default} & \multicolumn{2}{c}{\textsc{RFGraph}, tuned} & \multicolumn{2}{c}{TFM4GAD}\\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
        r'Minus & Organic (8) & All 17 & Organic (8) & All 17 & Organic (8) & All 17\\\midrule']
    for name, t in gnn.items():
        g = t.set_index(['dataset', 'seed']).AUPRC * 100
        cells = []
        for tname, tree in list(trees.items()) + [('TFM4GAD', tfm)]:
            for panel in ('organic', 'all'):
                r = _pairs(tree, g, PANELS[panel])
                recs.append(dict(detector=tname, minus=name, panel=panel, **r))
                cells.append(_ci(r, 1))
        lines.append(' & '.join([name] + cells) + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (fig / 'table_margins.tex').write_text('\n'.join(lines) + '\n')
    margins = pd.DataFrame(recs)
    margins.to_csv(OUT / 'margins.csv', index=False)
    print('\n== Leak columns'); print(leak.assign(cell=[f'{r.delta:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]' for r in leak.itertuples()])
                                      .pivot(index=['learner', 'contrast'], columns='scope', values='cell').to_string())
    print('\n== Margins (tree or TFM4GAD minus GNN)')
    print(margins.assign(cell=[f'{r.delta:+.1f} [{r.lo:+.1f},{r.hi:+.1f}]' for r in margins.itertuples()])
          .pivot(index='minus', columns=['detector', 'panel'], values='cell').to_string())


def mgs_tex(contrasts, types):
    """Appendix: MGS (K = 19 primary, K = 5 sensitivity) against the reference, ROSE and SMOTE."""
    c = contrasts.set_index(['detector', 'arm', 'reference', 'panel'])
    t = types.set_index(['detector', 'arm', 'type'])
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{\textbf{Multivariate Gaussian SMOTE} (\Scarce{20}, paired differences in AUPRC points, '
             r'95\% interval). $K=19$: primary arm, one Gaussian fitted to the 20 labelled anomalies; $K=5$: '
             r'sensitivity arm; in SpaceGNN, $K$ is capped by the anomalies of each mini-batch. Ref.: class '
             r'weighting (unresampled context for TabPFN). Swaps and '
             r'cliques: the eight injected benchmarks with type labels. TFM4GAD and the tuned trees were not run.}',
             r'\label{tab:app-mgs}', r'\begin{adjustbox}{max width=\linewidth}', r'\begin{tabular}{lllllll}\toprule',
             r'Detector & $K$ & MGS minus & Organic (8) & Injected (9) & Swaps (8) & Cliques (8)\\\midrule']
    for det, _, ref, _, _ in DETECTORS:
        if (det, 'mgs', ref, 'injected') not in c.index:
            continue
        for arm, k in (('mgs', 19), ('mgs_k5', 5)):
            for base, name in ((ref, 'Ref.'), ('rose', 'ROSE'), ('smote', 'SMOTE')):
                typed = arm if base == ref else f'{arm}_vs_{base}'
                cells = ([_ci(c.loc[(det, arm, base, panel)]) for panel in ('organic', 'injected')]
                         + [_ci(t.loc[(det, typed, kind)]) for kind in ('contextual', 'structural')])
                lines.append(' & '.join([LABEL[det] if (arm, base) == ('mgs', ref) else '',
                                         f'${k}$' if base == ref else '', name] + cells) + r'\\')
            lines.append(r'\addlinespace[3pt]')
    lines[-1] = r'\bottomrule\end{tabular}\end{adjustbox}'
    lines.append(r'\end{table}')
    (LATEX / 'table_mgs.tex').write_text('\n'.join(lines) + '\n')


def mrq_tex(contrasts, types):
    """Appendix: UniGAD MRQ star views against the reference, ROS and forest-fire island views."""
    c = contrasts.set_index(['detector', 'arm', 'reference', 'panel'])
    t = types.set_index(['detector', 'arm', 'type'])
    cell = lambda frame, key: _ci(frame.loc[key]) if key in frame.index else '---'
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{\textbf{MRQ star views} (\Scarce{20}, paired differences in AUPRC points, 95\% interval; '
             r'exploratory). The view of a labelled anomaly is the anomaly with the one-hop neighbours kept by '
             r"UniGAD's MRQ sampler; 60 views to parity, the 20 distinct ones three times. Ref.: the reference of "
             r'the detector (class weighting; unresampled context for TabPFN). ROS: the same anomalies copied with '
             r'their full neighbourhood (trees and TabPFN: rows of $\Phi$; GNNs: hidden representation). Island '
             r'views: forest-fire views, not run in GHRN. Swaps and cliques: the eight injected benchmarks with '
             r'type labels.}',
             r'\label{tab:app-mrq}', r'\begin{adjustbox}{max width=\linewidth}', r'\begin{tabular}{llllll}\toprule',
             r'Detector & MRQ views minus & Organic (8) & Injected (9) & Swaps (8) & Cliques (8)\\\midrule']
    for det, _, ref, _, _ in DETECTORS:
        if (det, 'mrq', ref, 'injected') not in c.index:
            continue
        for base, name in ((ref, 'Ref.'), ('ros', 'ROS'), ('island', 'Island views')):
            typed = 'mrq' if base == ref else f'mrq_vs_{base}'
            cells = ([cell(c, (det, 'mrq', base, panel)) for panel in ('organic', 'injected')]
                     + [cell(t, (det, typed, kind)) for kind in ('contextual', 'structural')])
            lines.append(' & '.join([LABEL[det] if base == ref else '', name] + cells) + r'\\')
        lines.append(r'\addlinespace[3pt]')
    lines[-1] = r'\bottomrule\end{tabular}\end{adjustbox}'
    lines.append(r'\end{table}')
    (LATEX / 'table_mrq.tex').write_text('\n'.join(lines) + '\n')


def tuning_tex(out):
    cell = {(r.learner, r.contrast, r.panel): r for r in out.itertuples()}
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{\textbf{Tuning the tree detectors and ROSE} (\Scarce{20}, paired differences in AUPRC points, '
             r'95\% interval). CW: class weighting.}', r'\label{tab:app-tuning-effect}',
             r'\begin{adjustbox}{max width=\linewidth}', r'\begin{tabular}{lllll}\toprule',
             r'Detector & Contrast & Organic (8) & Injected (9) & All 17\\\midrule']
    for learner in ('XGBGraph', 'RFGraph'):
        for i, c in enumerate(('tuned CW - default CW', 'ROSE - CW, default', 'ROSE - CW, tuned',
                               'change in ROSE - CW after tuning')):
            cells = [_ci(dict(delta=cell[learner, c, p].delta, lo=cell[learner, c, p].lo, hi=cell[learner, c, p].hi))
                     for p in ('organic', 'injected', 'all')]
            label = c.replace(' - ', ' $-$ ').replace('change', 'Change').replace('tuned CW', 'Tuned CW')
            lines.append(' & '.join([r'\textsc{%s}' % learner if i == 0 else '', label] + cells) + r'\\')
        if learner == 'XGBGraph':
            lines.append(r'\addlinespace[3pt]')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_tuning.tex').write_text('\n'.join(lines) + '\n')


DS_NAME = {'reddit': 'Reddit', 'weibo': 'Weibo', 'amazon': 'Amazon', 'yelp': 'YelpChi', 'tfinance': 'T-Fin.',
           'tolokers': 'Tolokers', 'questions': 'Questions', 'fdcompcn': 'FDComp.'}


def organic_tex(rows, arm='rose'):
    """ROSE gain per organic dataset and detector; bold = split-bootstrap interval excludes 0."""
    rng = np.random.default_rng(3407)
    datasets = sorted(plan.ORGANIC, key=lambda d: DS_NAME[d])
    recs, lines = [], [
        r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{\textbf{ROSE on each organic benchmark} (gain over the reference of each detector, AUPRC '
        r'points, mean of ten paired splits). Bold: 95\% bootstrap interval over the ten splits excludes '
        r'zero; it resamples splits only, so it describes that benchmark and its ten splits (80 cells, unadjusted). Last column: datasets with a positive mean.}',
        r'\label{tab:organic-datasets}', r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{l' + 'r' * len(datasets) + r'r}\toprule',
        'Detector & ' + ' & '.join(DS_NAME[d] for d in datasets) + r' & $>0$\\\midrule']
    for name, family, ref, _, _ in DETECTORS:
        d = rows[rows.detector.eq(name) & rows.dataset.isin(datasets)]
        wide = d.pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
        delta = (wide[arm] - wide[ref]).dropna()
        cells, pos = [], 0
        for ds in datasets:
            v = delta.xs(ds).to_numpy()
            lo, hi = np.quantile(rng.choice(v, (BOOTSTRAPS, len(v))).mean(axis=1), [0.025, 0.975])
            recs.append(dict(detector=name, dataset=ds, delta=v.mean(), lo=lo, hi=hi, n=len(v)))
            pos += v.mean() > 0
            t = f'{v.mean():+.1f}'
            cells.append(r'$\mathbf{' + t + '}$' if lo > 0 or hi < 0 else f'${t}$')
        if name in ('RFGraph tuned', 'SpaceGNN'):
            lines.append(r'\addlinespace[2pt]')
        lines.append(f'{LABEL[name]} & ' + ' & '.join(cells) + f' & {pos}/{len(datasets)}' + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_organic_datasets.tex').write_text('\n'.join(lines) + '\n')
    out = pd.DataFrame(recs)
    out.to_csv(OUT / 'organic_per_dataset.csv', index=False)
    print('\n== ROSE gain per organic dataset (* = split interval excludes 0)')
    out['cell'] = [f"{r.delta:+.1f}{'*' if r.lo > 0 or r.hi < 0 else ' '}" for r in out.itertuples()]
    print(out.pivot(index='detector', columns='dataset', values='cell').reindex([d[0] for d in DETECTORS]).to_string())


def selection(rows):
    """Can validation tell when to resample? Per split, keep the strategy with the
    best validation AUPRC (20 anomalies + 80 normals); gain of that choice over
    always using the reference. `pair`: reference or ROSE only; `all`: every
    strategy available for the detector."""
    out = []
    for name, _, ref, _, _ in DETECTORS:
        d = rows[rows.detector.eq(name) & rows.val_AUPRC.notna()]
        test = d.pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
        val = d.pivot(index=['dataset', 'seed'], columns='arm', values='val_AUPRC')
        if ref not in test or 'rose' not in test:
            continue
        for rule, arms in (('pair', [ref, 'rose']),
                           ('all', [a for a in ARMS if a not in ('rose_x', *MGS, *MRQ) and a in test and test[a].notna().mean() > 0.98])):
            t, v = test[arms].dropna(), val[arms].dropna()
            idx = t.index.intersection(v.index)
            t, v = t.loc[idx], v.loc[idx]
            pick = v.to_numpy().argmax(axis=1)
            p = pd.DataFrame({'absolute': t.to_numpy()[np.arange(len(t)), pick],
                              'baseline': t[ref].to_numpy()}, index=idx).reset_index()
            share = float((np.array(arms)[pick] != ref).mean())
            means = t.groupby('dataset').mean()
            p = p.assign(oracle=p.dataset.map(means.max(axis=1) - means[ref]))
            for panel, datasets in PANELS.items():
                q = p[p.dataset.isin(datasets)]
                if set(q.dataset) == set(datasets):
                    out.append(dict(detector=name, rule=rule, n_strategies=len(arms), panel=panel,
                                    share_not_reference=share,
                                    oracle_per_dataset=q.groupby('dataset').oracle.first().mean(),
                                    **contrast(q)))
    out = pd.DataFrame(out)
    out.to_csv(OUT / 'selection.csv', index=False)
    cell = {(r.detector, r.rule, r.panel): r for r in out.itertuples()}
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{\textbf{Selecting the strategy on validation data} (\Scarce{20}). Test AUPRC gain, '
             r'over always using the reference, of the strategy with the best validation AUPRC in each '
             r'split; 95\% interval, bold when it excludes zero. Pair: reference or ROSE; All: the $n$ strategies '
             r'of Tables~\ref{tab:cross-family} and \ref{tab:app-cross-family-other} available for the detector '
             r'(ROSE on $X$ and MGS excluded). Oracle: mean gain on the organic panel when each benchmark uses the '
             r'strategy with the best mean test AUPRC over its ten splits; fixed per benchmark, so per-split '
             r'selection can exceed it.}',
             r'\label{tab:app-selection}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{lllrrlll}\toprule',
             r'& \multicolumn{3}{c}{Pair} & & \multicolumn{3}{c}{All}\\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){6-8}',
             r'Detector & Organic & Oracle & Injected & $n$ & Organic & Oracle & Injected\\\midrule']

    def fmt(r):
        v = f'{r.delta:+.2f}'
        return (r'$\mathbf{' + v + '}$' if r.lo > 0 or r.hi < 0 else f'${v}$') + f' $[{r.lo:+.2f},{r.hi:+.2f}]$'
    for n in [d[0] for d in DETECTORS]:
        if (n, 'pair', 'organic') in cell:
            orc = lambda r: f'${r.oracle_per_dataset:+.2f}$'
            lines.append(' & '.join([LABEL[n], fmt(cell[n, 'pair', 'organic']), orc(cell[n, 'pair', 'organic']),
                                     fmt(cell[n, 'pair', 'injected']), str(cell[n, 'all', 'organic'].n_strategies),
                                     fmt(cell[n, 'all', 'organic']), orc(cell[n, 'all', 'organic']),
                                     fmt(cell[n, 'all', 'injected'])]) + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_selection.tex').write_text('\n'.join(lines) + '\n')
    out['cell'] = [f"{r.delta:+.2f}{'*' if r.lo > 0 or r.hi < 0 else ' '} [{r.lo:+.2f},{r.hi:+.2f}]" for r in out.itertuples()]
    print('\n== Validation-selected strategy minus reference (test AUPRC)')
    print(out[out.panel.ne('all')].pivot(index='detector', columns=['rule', 'panel'], values='cell')
          .reindex([d[0] for d in DETECTORS]).to_string())
    return out


def appendix_tex(types=None, var=None):
    """Appendix tables: gain by anomaly type per detector; variance shares."""
    fig = LATEX
    order = [d[0] for d in DETECTORS]

    def ci(r):
        v = f'{r.delta:+.2f}'
        v = r'\mathbf{' + v + '}' if r.lo > 0 or r.hi < 0 else v
        return f'${v}$ $[{r.lo:+.2f},{r.hi:+.2f}]$ ({r.wins}/{r.n_datasets})'
    if types is not None:
        t = types[types.arm.eq('rose')].set_index(['detector', 'type'])
        vs = types[types.arm.eq('rose_vs_ros')].set_index(['detector', 'type'])
        lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
                 r'\caption{\textbf{ROSE by injected anomaly type, all detectors} (\Scarce{20}, eight '
                 r'injected benchmarks with type labels). Each type is scored against all normal test '
                 r'nodes. Ref.: AUPRC $\times100$ of the reference (class weighting; unweighted for the '
                 r'in-context models). $\Delta$: ROSE minus reference, 95\% interval, datasets improved. '
                 r'ROSE $-$ ROS: the same contrast against duplication, which isolates the noise.}',
                 r'\label{tab:app-types-detectors}', r'\begin{adjustbox}{max width=\linewidth}',
                 r'\begin{tabular}{lrllrll}\toprule',
                 r'& \multicolumn{3}{c}{Attribute swaps (contextual)} & \multicolumn{3}{c}{Cliques (structural)}\\',
                 r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
                 r'Detector & Ref. & $\Delta$ & ROSE $-$ ROS & Ref. & $\Delta$ & ROSE $-$ ROS\\\midrule']
        for n in order:
            if (n, 'contextual') in t.index:
                c, st = t.loc[(n, 'contextual')], t.loc[(n, 'structural')]
                short = lambda r: ci(r).rsplit(' (', 1)[0]
                lines.append(f"{LABEL[n]} & ${c.baseline:.1f}$ & {ci(c)} & {short(vs.loc[(n, 'contextual')])} & "
                             f"${st.baseline:.1f}$ & {ci(st)} & {short(vs.loc[(n, 'structural')])}" + r'\\')
        lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
        (fig / 'table_types_detectors.tex').write_text('\n'.join(lines) + '\n')
    if var is not None:
        v = var.groupby('detector')[['n_strategies', 'split', 'strategy', 'split_sd', 'strategy_range']].mean().reindex(order)
        lines = [r'\begin{table}[!htbp]', r'\centering\small',
                 r'\caption{\textbf{Sources of organic AUPRC variation, all detectors.} Mean within-dataset '
                 r'shares (\%) across ten splits and the strategies available for each detector among its '
                 r'reference, unweighted training, ROS, ROSE and SMOTE (\Scarce{20}, eight organic datasets). '
                 r'In AUPRC points: standard deviation over splits of the strategy-averaged score, and range '
                 r'of the split-averaged score over strategies, both averaged over datasets.}',
                 r'\label{tab:app-variance-detectors}',
                 r'\begin{tabular}{lrrrrr}\toprule',
                 r'& & \multicolumn{2}{c}{Share (\%)} & \multicolumn{2}{c}{AUPRC points}\\',
                 r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
                 r'Detector & Strategies & Split & Strategy & SD over splits & Range over strategies\\\midrule']
        lines += [f'{LABEL[n]} & {r.n_strategies:.0f} & {r.split:.0f} & {r.strategy:.0f} & {r.split_sd:.1f} & '
                  f'{r.strategy_range:.1f}' + r'\\' for n, r in v.iterrows()]
        lines += [r'\bottomrule\end{tabular}', r'\end{table}']
        (fig / 'table_variance_detectors.tex').write_text('\n'.join(lines) + '\n')


def recipe_appendix_tex(out):
    """Per graph group and detector: both types, with intervals."""
    title = {'supports': 'Three bag-of-words graphs', 'hosts': 'Six organic hosts'}
    name = {'standard': 'Standard', 'preserving': 'Preserving'}

    def ci(r, col):
        e, lo, hi = r[col], r[col + '_lo'], r[col + '_hi']
        v = f'{e:+.2f}'
        return (r'$\mathbf{' + v + '}$' if lo > 0 or hi < 0 else f'${v}$') + f' $[{lo:+.2f},{hi:+.2f}]$'
    lines = [r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\caption{\textbf{Two injection recipes on the same graphs, both anomaly types} (\Scarce{20}). '
             r'Ref.: reference AUPRC $\times100$ on the type; $\Delta$: ROSE minus reference with its 95\% '
             r'interval (graphs, realisations, splits). Norm lift and degree lift: AUPRC of the label-free '
             r'score on attribute swaps (norm, with the more informative sign in each split) and on dense groups '
             r'(degree), divided by prevalence.}',
             r'\label{tab:app-recipe}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{lllrrrlrl}\toprule',
             r'& & & & & \multicolumn{2}{c}{Attribute swaps} & \multicolumn{2}{c}{Dense groups}\\',
             r'\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
             r'Graphs & Detector & Recipe & Norm lift & Degree lift & Ref. & $\Delta$ & Ref. & $\Delta$\\']
    for group in ('supports', 'hosts'):
        lines.append(r'\midrule')
        first = True
        for l, *_ in RECIPE_LEARNERS:
            for rec in ('standard', 'preserving'):
                d = out[out.group.eq(group) & out.recipe.eq(rec) & out.learner.eq(l)]
                if d.empty:
                    continue
                r = d.iloc[0]
                lines.append(' & '.join([title[group] if first else '', RECIPE_NAME[l] if rec == 'standard' else '',
                                         name[rec], f'${r.norm_lift:.1f}\\times$', f'${r.degree_lift:.1f}\\times$',
                                         f'${r.ref_contextual:.1f}$', ci(r, 'd_contextual'),
                                         f'${r.ref_structural:.1f}$', ci(r, 'd_structural')]) + r'\\')
                first = False
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_recipe_appendix.tex').write_text('\n'.join(lines) + '\n')


def bandwidth(rows):
    """ROSE bandwidth ladder (imblearn shrinkage; 0 = ROS, 1 = ROSE as run everywhere
    else): gain over class weighting at each multiplier, and with the multiplier of
    each dataset picked in hindsight on the test AUPRC (an upper bound, not a method)."""
    tags = {'s010': 0.1, 's025': 0.25, 's050': 0.5, 's200': 2.0}
    grid = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
    recs, lines = [], [
        r'\begin{table}[!htbp]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}',
        r'\caption{\textbf{ROSE at other bandwidths} (\Scarce{20}, AUPRC points over class weighting, 95\% '
        r'interval). The window of ROSE is multiplied by $s$: $s=1$ is ROSE and $s=0$ is ROS, with the same '
        r'sources and unit noise in every column. BWGNN: synthetic input nodes '
        r'(Appendix~\ref{app:input-rose}), $s=0$ not run. Best: the $s$ with the highest mean test AUPRC, '
        r'chosen per dataset in hindsight (an optimistic upper bound). Bold: interval excludes zero.}',
        r'\label{tab:app-bandwidth}', r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{ll' + 'l' * (len(grid) + 1) + r'}\toprule',
        ' & '.join(['Detector', 'Panel'] + [f'$s={s:g}$' for s in grid] + ['Best']) + r'\\\midrule']
    for det, name, learner, folder, prefix, known in (
            ('XGBGraph default', r'\textsc{XGBGraph}', 'xgb_graph', 'results_rebuttal_rose_bandwidth', 'rose_',
             {0.0: 'ros', 1.0: 'rose'}),
            ('RFGraph default', r'\textsc{RFGraph}', 'rf_graph', 'results_rebuttal_rose_bandwidth', 'rose_',
             {0.0: 'ros', 1.0: 'rose'}),
            ('BWGNN', 'BWGNN', 'bwgnn', 'results_rebuttal_rose_bandwidth_bwgnn', 'rose_x_', {1.0: 'rose_x'})):
        base = rows[rows.detector.eq(det)].pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
        new = _read(folder, learner).pivot(index=['dataset', 'seed'], columns='arm', values='AUPRC') * 100
        curve = pd.DataFrame({**{v: base[a] for v, a in known.items()},
                              **{v: new[prefix + t] for t, v in tags.items()}}).sort_index(axis=1)
        best = curve.groupby('dataset').mean().idxmax(axis=1)
        pick = curve.columns.get_indexer(best.reindex(curve.index.get_level_values('dataset')))
        hind = pd.Series(curve.to_numpy()[np.arange(len(curve)), pick], index=curve.index)
        for panel in ('organic', 'injected'):
            cells = []
            for v in grid:
                if v not in curve:
                    cells.append('---')
                    continue
                r = _pairs(curve[v], base['weight_only'], PANELS[panel])
                recs.append(dict(detector=det, panel=panel, shrinkage=v, reference='class weighting', **r))
                cells.append(_ci(r))
                if v != 1.0:
                    recs.append(dict(detector=det, panel=panel, shrinkage=v, reference='shrinkage 1',
                                     **_pairs(curve[v], curve[1.0], PANELS[panel])))
            for ref, col in (('class weighting', base['weight_only']), ('shrinkage 1', curve[1.0])):
                r = _pairs(hind, col, PANELS[panel])
                recs.append(dict(detector=det, panel=panel, shrinkage='best', reference=ref, **r))
                if ref == 'class weighting':
                    cells.append(_ci(r))
            lines.append(' & '.join([name if panel == 'organic' else '', panel.capitalize()] + cells) + r'\\')
            print(f'{det:18s} {panel:9s} best s per dataset:',
                  best[best.index.isin(PANELS[panel])].value_counts().sort_index().to_dict())
        lines.append(r'\addlinespace[3pt]')
    lines[-1:] = [r'\bottomrule\end{tabular}\end{adjustbox}', r'\end{table}']
    (LATEX / 'table_bandwidth.tex').write_text('\n'.join(lines) + '\n')
    out = pd.DataFrame(recs)
    out.to_csv(OUT / 'bandwidth.csv', index=False)
    out['cell'] = [f"{r.delta:+.2f} [{r.lo:+.2f},{r.hi:+.2f}]{'*' if r.lo > 0 or r.hi < 0 else ''}" for r in out.itertuples()]
    for ref in ('class weighting', 'shrinkage 1'):
        print(f'\n== ROSE bandwidth ladder, paired gain over {ref} (n_trials min {out.n_trials.min()})')
        print(out[out.reference.eq(ref)].pivot(index=['detector', 'panel'], columns='shrinkage', values='cell')
              .fillna('').to_string())
    return out


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    (LATEX).mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    parts = sys.argv[1:] or ['table', 'types', 'variance', 'extras', 'bandwidth', 'recipe', 'ladder']
    rows = load() if {'table', 'types', 'variance', 'extras', 'bandwidth'} & set(parts) else None
    contrasts = table(rows) if 'table' in parts else None
    types = by_type(rows) if 'types' in parts else None
    if contrasts is not None:
        fig = LATEX
        tex_table(contrasts, ('none', 'ros', 'rose', 'smote', 'mgs', 'rose_x'), fig / 'table_cross_family.tex',
                  r'\textbf{Resampling across detector families (\Scarce{20}).} Ref.: test AUPRC '
                  r'($\times100$) of the reference of each detector. Other columns: paired gain '
                  r'over that reference, averaged over ten splits, then datasets. Unw.: unweighted '
                  r'training. MGS: Multivariate Gaussian SMOTE. ROSE on $X$: the noise is applied to the node attributes only (trees: '
                  r'the block $X$ of $\Phi$; GNNs: synthetic input nodes, Section~\ref{sec:injected}). '
                  r'Bold: hierarchical-bootstrap 95\% interval excludes zero; ---: not run.',
                  'tab:cross-family', stacked=True)
        tex_table(contrasts, ('adasyn', 'island', 'godm'), fig / 'table_cross_family_other.tex',
                  r'\textbf{Remaining samplers across detectors (\Scarce{20}).} Same columns as '
                  r'Table~\ref{tab:cross-family}. Views: island views; GODM: 169 of 170 trials.', 'tab:app-cross-family-other',
                  place='!htbp')
    if contrasts is not None and types is not None:
        figure(types, contrasts)
        mgs_tex(contrasts, types)
        mrq_tex(contrasts, types)
    var = variance(rows) if 'variance' in parts else None
    if rows is not None:
        appendix_tex(types, var)
        organic_tex(rows)
        selection(rows)
        tuning_tex(tuning(rows))
    if 'extras' in parts:
        extras(rows)
    if 'bandwidth' in parts:
        bandwidth(rows)
    if 'ladder' in parts:
        ladder()
    if 'recipe' in parts:
        recipe()
    print(f'\n[{BOOTSTRAPS} bootstrap replicates] -> {OUT}')
