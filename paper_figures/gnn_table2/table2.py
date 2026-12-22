"""
Table 2 of the FNOML paper for the GNN 6x6 continuation models (v3_lte_cont_off30/best.pth, H epoch 183, Ca II epoch 184):
delta (median, P10, P90) from to_h5.py (delta_<ATOM>_<name>.json) and the line-core NMAE in % of I_wing as
zaug_paper_figs/scripts/wing_nmae.py (core index 50, I_wing the mean Multi3D intensity at the wavelength farthest from line
centre), from the intensities of forward.sh against the paper's Multi3D reference; nw072100 H-alpha on the full 720 x 720 x 635
grid. The FFNO values of the paper (aa_example.tex Table 2) and the first 100 epochs of the GNN (eval/table2, delta only for
H; gnn_ffnoml_6x6_forward_CA_20261217 for Ca II) next to them. Also the pixel correlation r of the line core over far-wing
ratios and the check of the reference with the present Forward.jl (bifrost mode, en024048_hion_385). Writes table2.log and
table2_gnn.tex.
"""
import json, h5py, numpy as np
R = '/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222/'
REF = '/mn/stornext/d9/data/harshm/data/ffnoml/reference/multi3d_synthesis/'
C = 299792.458
SNAPS = ['en024048_hion_385', 'nw012023_1050', 'ch024031_by200bz005_450', 'cbh24_s0957', 'nw072100_s481']
LABEL = {'en024048_hion_385': r'en024048\_hion 385', 'nw012023_1050': 'nw012023 1050', 'ch024031_by200bz005_450': r'ch024031\_by200bz005 450',
         'cbh24_s0957': 'cbh24 957', 'nw072100_s481': 'nw072100 481'}
FFNO = {'H': {'en024048_hion_385': (0.040, 0.002, 0.307, 0.9), 'nw012023_1050': (0.041, 0.008, 0.403, 1.6),
              'ch024031_by200bz005_450': (0.032, 0.009, 0.244, 1.4), 'cbh24_s0957': (0.185, 0.003, 0.795, 7.2),
              'nw072100_s481': (0.074, 0.007, 0.496, 5.5)},
        'CA': {'en024048_hion_385': (0.171, 0.000, 0.317, 1.4), 'nw012023_1050': (0.281, 0.001, 1.560, 2.6),
               'ch024031_by200bz005_450': (0.066, 0.000, 0.510, 2.8), 'cbh24_s0957': (0.244, 0.001, 5.920, 4.7),
               'nw072100_s481': (2.569, 0.001, 12.281, 4.1)}}
# first 100 epochs (v3_lte_seed777): H delta from eval/table2/table2_H.log (nw072100 on the 240 grid), Ca II delta + NMAE from
# gnn_ffnoml_6x6_forward_CA_20261217/table2_CA.log
GNN100 = {'H': {'en024048_hion_385': (0.185, 0.000, 1.662, None), 'nw012023_1050': (0.217, 0.000, 1.360, None),
                'ch024031_by200bz005_450': (0.196, 0.001, 0.979, None), 'cbh24_s0957': (0.326, 0.009, 2.321, None),
                'nw072100_s481': (0.288, 0.000, 1.703, None)},
          'CA': {'en024048_hion_385': (0.109, 0.001, 0.506, 1.7), 'nw012023_1050': (0.120, 0.001, 1.117, 3.7),
                 'ch024031_by200bz005_450': (0.142, 0.001, 0.793, 5.0), 'cbh24_s0957': (0.328, 0.007, 11.016, 6.4),
                 'nw072100_s481': (1.456, 0.000, 7.251, 4.9)}}

def load(path, atom):
    with h5py.File(path) as f:
        return f[f'{atom}/intensity'][...].astype(float), f[f'{atom}/wave'][:]

out = []
def say(s=''):
    print(s); out.append(s)

for atom in ('H', 'CA'):
    a, _ = load(REF + f'intensity_bifrost_en024048_hion_385_{atom}.h5', atom)
    b, _ = load(R + f'IO/intensity_bifrost_en024048_hion_385_{atom}.h5', atom)
    say(f'{atom} reference check en024048_hion_385: max |rel diff| {np.nanmax(np.abs(b - a) / np.abs(a)):.2e}')

rows = {}
for atom in ('H', 'CA'):
    say(f"\n{'H-alpha' if atom == 'H' else 'Ca II 8542'}\n{'atmosphere':26s} {'GNN median':>10s} {'P10':>6s} {'P90':>7s} {'NMAE':>5s} {'r':>6s}"
        f" | FFNO median P10 P90 NMAE | GNN ep 1-100 median P10 P90 NMAE | grid, px, far wing, epoch")
    for name in SNAPS:
        full = atom == 'H' and name == 'nw072100_s481'
        n = name + ('full' if full else '')
        X, w = load(R + f'training_FFNO3D_zscale_expand_lognlte/intensity_ml_{n}_FFNO3D_{atom}.h5', atom)
        M, wm = load(REF + ('level-fractions-capacity/' if full else '') + f'intensity_bifrost_{n}_{atom}.h5', atom)
        assert np.allclose(w, wm)
        X = X.reshape(-1, w.size); M = M.reshape(-1, w.size); g = np.isfinite(X).all(1) & np.isfinite(M).all(1)
        iw = int(np.argmax(np.abs(C * (w - w[50]) / w[50])))
        x, y = X[g, 50], M[g, 50]; Iw = M[g, iw].mean()
        nmae = 100 * np.mean(np.abs(x - y)) / Iw
        r = np.corrcoef(x / X[g, iw].mean(), y / Iw)[0, 1]
        d = json.load(open(R + f'delta_{atom}_{n}.json'))
        f, h = FFNO[atom][name], GNN100[atom][name]
        rows[atom, name] = (d['median'], d['p10'], d['p90'], nmae)
        say(f"{name:26s} {d['median']:10.3f} {d['p10']:6.3f} {d['p90']:7.3f} {nmae:5.1f} {r:6.3f} | {f[0]:.3f} {f[1]:.3f} {f[2]:.3f} {f[3]:.1f} | "
            f"{h[0]:.3f} {h[1]:.3f} {h[2]:.3f} {'-' if h[3] is None else f'{h[3]:.1f}'} | "
            f"{'x'.join(map(str, d['grid']))}, {g.sum()} px, {C * (w[iw] - w[50]) / w[50]:+.0f} km/s, ep {d['epoch']}")
        say(f"{'':26s} per-level median delta: " + ' '.join(f'{v:.3f}' for v in d['per_level_median']))
open(R + 'table2.log', 'w').write('\n'.join(out) + '\n')

tex = [r'\begin{table}[htbp]', r'    \centering', r'    \footnotesize', r'    \setlength{\tabcolsep}{2pt}',
       r'    \begin{tabular}{l c c c c}', r'        \hline \hline', r'        Atmosphere & Median & P10 & P90 & Core NMAE \\',
       r'         & & & & [\% of $I_{\rm wing}$] \\', r'        \hline']
for atom in ('H', 'CA'):
    tex.append(r'        \multicolumn{5}{l}{\ion{' + ('H}{i' if atom == 'H' else 'Ca}{ii') + r'}, GNN} \\')
    for name in SNAPS:
        m, p10, p90, nm = rows[atom, name]
        tex.append(f'        {LABEL[name]:28s}& {m:.3f} & {p10:.3f} & {p90:.3f} & {nm:.1f} \\\\')
    tex.append(r'        \hline')
tex += [r'    \end{tabular}',
        r'    \caption{As Table~\ref{tab:metrics}, for the GNN trained on the same training and validation snapshots: population errors $\delta$ over all voxels and levels of the native grid, and the line-core NMAE relative to $I_{\rm wing}$. For nw072100 481, the \ion{H}{i} populations and H$\alpha$ NMAE on the $720\times720\times635$ grid, and the \ion{Ca}{ii} populations and NMAE on the $240\times240\times450$ grid.}',
        r'    \label{tab:metrics_gnn}', r'\end{table}']
open(R + 'table2_gnn.tex', 'w').write('\n'.join(tex) + '\n')
