"""Conjugate Beam Method Solver - 100% offline Streamlit app.
Run:  pip install streamlit plotly numpy sympy pandas   then   streamlit run app.py
No CDN, web fonts or remote scripts are used (Plotly and KaTeX ship inside the packages)."""
import html as H
import numpy as np, pandas as pd, sympy as sp
import streamlit as st, plotly.graph_objects as go

# ===ENGINE=== (pure numpy: exact piecewise polynomials, coefficients low->high in x)
def padd(a, b):
    r = np.zeros(max(len(a), len(b))); r[:len(a)] += a; r[:len(b)] += b; return r
def pe(p, x): return float(np.polyval(np.asarray(p, float)[::-1], x))
def pint(p): p = np.asarray(p, float); return np.concatenate([[0.0], p / np.arange(1, len(p) + 1)])
def pmul(a, b): return np.convolve(a, b)

def ei_at(m, x):
    e = m['EI']
    for a, b, k in m['zones']:
        if a < x < b: e = m['EI'] * k
    return e

def breaks(m):
    s = {0.0, float(m['L'])} | {float(x) for x, _ in m['sup']}
    for a, b, _ in m['zones']: s |= {a, b}
    for t, x1, x2, _, _ in m['loads']:
        s.add(x1)
        if t == 'Distributed load': s.add(x2)
    return sorted({round(float(v), 9) for v in s if 0 <= v <= m['L']})

def letters(m):
    return {x: chr(65 + i % 26) + (str(i // 26) if i > 25 else '') for i, x in enumerate(breaks(m))}

def real_in(m):
    S = dict(sup=[], hin=[], pts=[], mom=[], dist=[])
    for x, t in m['sup']:
        if t == 'Hinge': S['hin'].append(x)
        else: S['sup'].append((x, {'Fixed': 'F', 'Guided': 'G'}.get(t, 'R')))
    for t, x1, x2, v1, v2 in m['loads']:
        if t == 'Point load': S['pts'].append((x1, -v1))
        elif t == 'Moment': S['mom'].append((x1, v1))
        elif x2 > x1:
            s = (v2 - v1) / (x2 - x1); S['dist'].append((x1, x2, np.array([-(v1 - s * x1), -s])))
    return S

def conj_in(m, pcs):
    L = m['L']; S = dict(sup=[], hin=[], pts=[], mom=[], dist=[])
    has = lambda x: any(t != 'Hinge' and abs(xx - x) < 1e-9 for xx, t in m['sup'])
    for x, t in m['sup']:
        if t == 'Guided': S['sup'].append((x, 'G'))
        elif t == 'Hinge': S['sup'].append((x, 'R'))
        elif 1e-9 < x < L - 1e-9: S['hin'].append(x)
        elif t != 'Fixed': S['sup'].append((x, 'R'))
    for x in (0.0, L):
        if not has(x): S['sup'].append((x, 'F'))
    for p in pcs: S['dist'].append((p['a'], p['b'], p['M'] / ei_at(m, (p['a'] + p['b']) / 2)))
    return S

def conj_map(m):
    """[(x, real type, conjugate type or None, rule text)]"""
    L = m['L']; out = []
    for x, t in sorted(m['sup']):
        ex = x < 1e-9 or x > L - 1e-9
        if t == 'Hinge': out.append((x, t, 'Roller', 'real hinge -> conjugate interior support'))
        elif t == 'Fixed': out.append((x, t, None, 'no slope, no displacement -> no shear, no moment: free end'))
        elif t == 'Guided': out.append((x, t, 'Guided', 'guided -> guided'))
        elif ex: out.append((x, t, t, 'exterior pin/roller -> same support'))
        else: out.append((x, t, 'Hinge', 'interior support (deflection 0, slope free) -> internal hinge'))
    for x in (0.0, L):
        if not any(t != 'Hinge' and abs(xx - x) < 1e-9 for xx, t in m['sup']):
            out.append((x, 'Free end', 'Fixed', 'free end (slope and deflection allowed) -> fixed end'))
    return sorted(out, key=lambda r: r[0])

def kn(S, s, inc):
    t = 1e-9 if inc else -1e-9; mm = f = 0.0
    for x, F in S['pts']:
        if x < s + t: mm += F * (s - x); f += F
    for x, M in S['mom']:
        if x < s + t: mm += M
    for a, b, c in S['dist']:
        e = min(b, s)
        if e > a:
            Q = pint(c); T = pint(pmul(c, [0, 1])); F = pe(Q, e) - pe(Q, a)
            mm += s * F - (pe(T, e) - pe(T, a)); f += F
    return mm, f

def solve(S, L, br):
    U = []
    for x, k in S['sup']:
        if k != 'G': U.append((x, 'V'))
        if k in 'FG': U.append((x, 'M'))
    mm, f = kn(S, L, True)
    rows = [([1.0 if t == 'V' else 0.0 for _, t in U], -f, 'Sum Fy = 0'),
            ([(L - x) if t == 'V' else 1.0 for x, t in U], -mm, 'Sum M about right end = 0')]
    for h in S['hin']:
        m2, _ = kn(S, h, False)
        rows.append(([(((h - x) if t == 'V' else 1.0) if x < h - 1e-9 else 0.0) for x, t in U], -m2, f'M at hinge x={h:g} = 0'))
    n = len(U)
    if n == 0 or len(rows) != n: return None
    A = np.array([r[0] for r in rows], float); b = np.array([r[1] for r in rows], float)
    if np.linalg.matrix_rank(A) < n: return None
    u = np.linalg.solve(A, b); R = [(x, t, float(v)) for (x, t), v in zip(U, u)]; pcs = []
    for a, b2 in zip(br[:-1], br[1:]):
        mid = (a + b2) / 2; V = np.zeros(1); M = np.zeros(1)
        def aF(F, x0):
            nonlocal V, M
            V = padd(V, [F]); M = padd(M, [-F * x0, F])
        for x, F in S['pts']:
            if x < mid: aF(F, x)
        for x, t, v in R:
            if x < mid:
                if t == 'V': aF(v, x)
                else: M = padd(M, [v])
        for x, v in S['mom']:
            if x < mid: M = padd(M, [v])
        for da, db, c in S['dist']:
            if da >= mid: continue
            Q = pint(c)
            if db <= mid:
                T = pint(pmul(c, [0, 1])); F = pe(Q, db) - pe(Q, da)
                V = padd(V, [F]); M = padd(M, [-(pe(T, db) - pe(T, da)), F])
            else:
                Q2 = pint(Q); V = padd(V, padd(Q, [-pe(Q, da)]))
                M = padd(M, padd(padd(Q2, [-pe(Q2, da)]), np.array([-da, 1.0]) * (-pe(Q, da))))
        pcs.append(dict(a=a, b=b2, V=V, M=M))
    return dict(R=R, pcs=pcs, rows=rows, U=U)

def check(m):
    cnt = {'Pin': 2, 'Roller': 1, 'Fixed': 3, 'Guided': 2, 'Hinge': 0}
    r = sum(cnt[t] for _, t in m['sup']); c = sum(t == 'Hinge' for _, t in m['sup']); msgs = []
    ns = [x for x, t in m['sup'] if t != 'Hinge']
    if not ns: msgs.append('No supports: the beam is a free body.')
    if len({round(x, 6) for x in ns}) < len(ns): msgs.append('Two supports sit at the same x.')
    if any(t == 'Fixed' and 1e-9 < x < m['L'] - 1e-9 for x, t in m['sup']): msgs.append('A fixed support must be at a beam end.')
    return r, c, 3 + c, msgs

def analyze(m):
    r, c, eq, msgs = check(m); o = dict(r=r, c=c, eq=eq, msgs=msgs, s='ok')
    if msgs or r < eq: o['s'] = 'uns'; return o
    if r > eq: o['s'] = 'ind'; return o
    br = breaks(m); o['real'] = solve(real_in(m), m['L'], br)
    if o['real'] is not None:
        o['cs'] = conj_in(m, o['real']['pcs']); o['conj'] = solve(o['cs'], m['L'], br)
    if o['real'] is None or o['conj'] is None:
        o['s'] = 'uns'; o['msgs'] = msgs + ['Equilibrium equations are singular: the supports form a mechanism.']
    return o

def piece(pcs, x, side=0):
    if side < 0: c = [p for p in pcs if x > p['a'] + 1e-9 and x <= p['b'] + 1e-9]; return c[0] if c else pcs[0]
    c = [p for p in pcs if x >= p['a'] - 1e-9 and x < p['b'] - 1e-9]; return c[0] if c else pcs[-1]
# ===/ENGINE===

UN = {'SI Metric (kN, m)': dict(len='m', F='kN', w='kN/m', M='kN·m', EI='kN·m²', E='GPa', I='mm⁴', k=1e-6, fac=(1.0, 1.0), d='mm', df=1000.0),
      'SI Small (N, mm)': dict(len='mm', F='N', w='N/mm', M='N·mm', EI='N·mm²', E='MPa', I='mm⁴', k=1.0, fac=(.001, .001), d='mm', df=1.0),
      'US Customary (kips, ft)': dict(len='ft', F='kips', w='kips/ft', M='kip·ft', EI='kip·ft²', E='ksi', I='in⁴', k=1 / 144, fac=(.3048, 4.44822), d='in', df=12.0)}
PD, PL = 'Point load', 'Distributed load'
PRE = {'Simply supported (UDL)': dict(L=6, sup=[('Pin', 0), ('Roller', 6)], zones=[], loads=[(PL, 0, 6, 10, 10)]),
       'Overhang + interior roller': dict(L=8, sup=[('Pin', 0), ('Roller', 6)], zones=[], loads=[(PD, 3, 0, 15, 0), (PL, 6, 8, 0, 12)]),
       'Compound: hinge + stepped EI': dict(L=8, sup=[('Fixed', 0), ('Hinge', 4), ('Roller', 8)], zones=[(0, 4, 2)], loads=[(PL, 0, 8, 10, 10)]),
       'Continuous (indeterminate)': dict(L=8, sup=[('Pin', 0), ('Roller', 4), ('Roller', 8)], zones=[], loads=[(PL, 0, 8, 10, 10)])}
S = st.session_state
g = lambda v: f'{v:.5g}'
def mk(cols, rows): return pd.DataFrame(rows, columns=cols).astype({c: float for c in cols if c != 'type'})
def load_preset(name):
    p = PRE[name]; S.unit = S.prev = 'SI Metric (kN, m)'; S.L = float(p['L']); S.EI = 20000.0; S.E = 200.0; S.I = 1e8
    S.stepped = bool(p['zones']); S.eimode = 'Direct EI'; S.sym = False
    S.sup = mk(['type', 'x'], p['sup']); S.zones = mk(['x1', 'x2', 'mult'], p['zones']); S.loads = mk(['type', 'x1', 'x2', 'v1', 'v2'], p['loads'])
    for k in ('sup_ed', 'zn_ed', 'ld_ed'): S.pop(k, None)
def convert():
    a, b = UN[S.prev]['fac'], UN[S.unit]['fac']; fl, ff = a[0] / b[0], a[1] / b[1]
    S.L *= fl; S.EI *= ff * fl * fl; S.sup['x'] *= fl; S.zones[['x1', 'x2']] *= fl; ld = S.loads
    for c in ('x1', 'x2'): ld[c] *= fl
    for i, t in ld['type'].items():
        if t == PD: ld.loc[i, 'v1'] *= ff
        elif t == 'Moment': ld.loc[i, 'v1'] *= ff * fl
        else: ld.loc[i, ['v1', 'v2']] *= ff / fl
    S.prev = S.unit
    for k in ('sup_ed', 'zn_ed', 'ld_ed'): S.pop(k, None)
if 'step' not in S: S.step = 1; S.showvm = False; load_preset('Simply supported (UDL)')

def get_model():
    u = UN[S.unit]; EI = 1.0 if S.sym else (S.EI if S.eimode == 'Direct EI' else S.E * S.I * u['k']); L = float(S.L)
    sup = []
    for r in S.sup.dropna().itertuples():
        x = min(max(float(r.x), 0.0), L)
        if r.type == 'Fixed': x = 0.0 if x < L / 2 else L
        sup.append((x, r.type))
    zones = [tuple(map(float, z)) for z in S.zones.dropna().itertuples(index=False)] if S.stepped else []
    loads = [(r.type, min(max(r.x1, 0), L), min(max(r.x2, 0), L), r.v1, r.v2) for r in S.loads.fillna(0).itertuples() if isinstance(r.type, str)]
    return dict(L=L, EI=EI, sup=sorted(sup, key=lambda s: s[0]), zones=zones, loads=loads)

# ---------- figures ----------
SYM = {'Pin': 'triangle-up', 'Roller': 'circle', 'Fixed': 'square', 'Guided': 'diamond', 'Hinge': 'circle-open'}
def beam_fig(m, pcs=None, prime='', cmap=None, title=''):
    L = m['L']; f = go.Figure(); br = breaks(m); let = letters(m); u = UN[S.unit]
    for a, b in zip(br[:-1], br[1:]):
        k = ei_at(m, (a + b) / 2) / m['EI']
        f.add_trace(go.Scatter(x=[a, b], y=[0, 0], mode='lines', line=dict(width=min(26, max(4, 5 * k)), color='#444'), showlegend=False, hoverinfo='skip'))
        if abs(k - 1) > 1e-9: f.add_annotation(x=(a + b) / 2, y=-.35, text=f'{g(k)}EI', showarrow=False)
    sups = [(x, t) for x, t in m['sup']] if cmap is None else [(x, t) for x, _, t, _ in cmap if t]
    for x, t in sups:
        f.add_trace(go.Scatter(x=[x], y=[-.08], mode='markers', marker=dict(symbol=SYM.get(t, 'square'), size=15, color='white' if t == 'Hinge' else '#c0392b', line=dict(width=2, color='#c0392b')), showlegend=False, hovertext=f'{t} at x={g(x)}'))
    if pcs is None:
        mw = max([max(abs(v1), abs(v2)) for t, _, _, v1, v2 in m['loads'] if t == PL] + [1e-9])
        for t, x1, x2, v1, v2 in m['loads']:
            if t == PD: f.add_annotation(x=x1, y=0.1, ax=0, ay=-55, axref='pixel', ayref='pixel', showarrow=True, arrowhead=2, arrowcolor='#c0392b', text=f'P={g(v1)} {u["F"]}', font=dict(color='#c0392b'))
            elif t == 'Moment': f.add_annotation(x=x1, y=.5, text=f'{"↻" if v1 > 0 else "↺"} M0={g(v1)} {u["M"]}', showarrow=False, font=dict(color='#c0392b'))
            elif x2 > x1:
                f.add_trace(go.Scatter(x=[x1, x1, x2, x2], y=[.1, .1 + v1 / mw * .9, .1 + v2 / mw * .9, .1], fill='toself', mode='lines', line=dict(color='#c0392b'), fillcolor='rgba(192,57,43,.18)', showlegend=False, hoverinfo='skip'))
                f.add_annotation(x=x1, y=.12 + v1 / mw * .9, text=f'{g(v1)}', showarrow=False, yshift=8); f.add_annotation(x=x2, y=.12 + v2 / mw * .9, text=f'{g(v2)} {u["w"]}', showarrow=False, yshift=8)
    else:
        q = [(p, np.linspace(p['a'], p['b'], 25)) for p in pcs]; vals = [[pe(p['M'], x) / ei_at(m, (p['a'] + p['b']) / 2) for x in xs] for p, xs in q]
        mx = max([abs(v) for r in vals for v in r] + [1e-12])
        for (p, xs), v in zip(q, vals):
            f.add_trace(go.Scatter(x=[xs[0], *xs, xs[-1]], y=[.1, *[.1 + t / mx * .9 for t in v], .1], fill='toself', mode='lines', line=dict(color='#1f5fff'), fillcolor='rgba(31,95,255,.2)', showlegend=False, hoverinfo='skip'))
        f.add_annotation(x=L, y=1.15, text=f'peak |M/EI| = {g(mx)}{"/EI" if S.sym else ""}', showarrow=False, xanchor='right')
    for x, c in let.items(): f.add_annotation(x=x, y=-.6, text=f'<b>{c}{prime}</b>', showarrow=False)
    for a, b in zip(br[:-1], br[1:]): f.add_annotation(x=(a + b) / 2, y=-.9, text=f'{g(b - a)} {u["len"]}', showarrow=False, font=dict(size=10))
    f.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), title=title, yaxis=dict(visible=False, range=[-1.1, 1.4]), xaxis=dict(range=[-.05 * L, 1.05 * L], zeroline=False), plot_bgcolor='white')
    return f

def curve_fig(m, pcs, key, title, scale=1.0, unit=''):
    f = go.Figure(); let = letters(m)
    for p in pcs:
        xs = np.linspace(p['a'], p['b'], 60); f.add_trace(go.Scatter(x=xs, y=[pe(p[key], x) * scale for x in xs], fill='tozeroy', mode='lines', showlegend=False))
    f.update_layout(height=260, title=f'{title} ({unit})', margin=dict(l=10, r=10, t=40, b=10))
    f.update_xaxes(tickvals=list(let), ticktext=[f'{c}<br>{g(x)}' for x, c in let.items()]); return f

def ptex(p):
    x = sp.Symbol('x'); e = sum(sp.Float(round(float(c), 6), 6) * x ** i for i, c in enumerate(p))
    return sp.latex(e) if e != 0 else '0'

def eq_tex(res, let, prime=''):
    nm = lambda x, t: f"{t}{prime}_{{{let[min(let, key=lambda k: abs(k - x))]}}}"; out = []
    for r, b, lab in res['rows']:
        terms = [(('' if abs(c - 1) < 1e-12 else g(c) + r'\cdot ') + nm(*u)) for c, u in zip(r, res['U']) if abs(c) > 1e-12]
        out.append(' + '.join(terms) + ' = ' + g(b) + r'\quad\text{(' + lab + ')}')
    out += [nm(x, t) + ' = ' + g(v) for x, t, v in res['R']]; return out

# ---------- screens ----------
def screen1():
    st.caption('Step 1 of 4'); st.title('Hello & Welcome to the Conjugate Beam Solver')
    st.write('The conjugate beam method replaces a real beam by a fictitious conjugate beam of the same length, loaded with the real beam’s M/EI diagram and with supports changed by fixed rules. In the conjugate beam, the shear V′ equals the real slope θ and the bending moment M′ equals the real deflection Δ. It only applies to statically determinate beams.')
    if st.button('Next → Draw Your Beam', type='primary'): S.step = 2; st.rerun()

def screen2():
    st.caption('Step 2 of 4')
    if st.button('← Back to Intro'): S.step = 1; st.rerun()
    st.header('Draw Your Beam'); top = st.container(); u = UN[S.unit]
    c = st.columns(4)
    for col, n in zip(c, PRE): col.button(n, on_click=load_preset, args=(n,), use_container_width=True)
    a, b = st.columns([2, 1]); a.selectbox('Unit system', list(UN), key='unit', on_change=convert); b.checkbox('Symbolic EI (results ÷ EI)', key='sym')
    a, b, c3 = st.columns(3)
    a.number_input(f'Beam length L ({u["len"]})', min_value=0.001, key='L', format='%g', help='Total length of the beam.')
    b.radio('Flexural rigidity', ['Direct EI', 'Separate E & I'], key='eimode', horizontal=True)
    c3.checkbox('Stepped EI zones', key='stepped', help='Add stiffness zones such as 2EI between x1 and x2.')
    if S.eimode == 'Direct EI': st.number_input(f'EI ({u["EI"]})', min_value=1e-9, key='EI', format='%g')
    else:
        d1, d2 = st.columns(2); d1.number_input(f'E ({u["E"]})', min_value=1e-9, key='E', format='%g'); d2.number_input(f'I ({u["I"]})', min_value=1e-9, key='I', format='%g')
        st.caption(f'EI = E·I × {g(u["k"])} = {g(S.E * S.I * u["k"])} {u["EI"]}')
    st.subheader('Supports and hinges'); st.caption(f'Add / edit / delete rows. x is the distance from the left end ({u["len"]}); fixed supports snap to an end.')
    S.sup = st.data_editor(S.sup, key='sup_ed', num_rows='dynamic', use_container_width=True, column_config={
        'type': st.column_config.SelectboxColumn('Type (Pin r=2, Roller r=1, Fixed r=3, Guided r=2, Hinge c=1)', options=['Pin', 'Roller', 'Fixed', 'Guided', 'Hinge'], required=True),
        'x': st.column_config.NumberColumn(f'x ({u["len"]})', min_value=0.0, max_value=float(S.L), format='%g')})
    if S.stepped:
        st.subheader('EI zones'); S.zones = st.data_editor(S.zones, key='zn_ed', num_rows='dynamic', use_container_width=True, column_config={'mult': st.column_config.NumberColumn('EI multiplier', min_value=0.01, format='%g')})
    st.subheader('Loads'); st.caption('Point load: x1, v1=P (down +). Distributed: x1→x2, v1=w1, v2=w2 (down +; equal values = UDL). Moment: x1, v1=M0 (clockwise +).')
    S.loads = st.data_editor(S.loads, key='ld_ed', num_rows='dynamic', use_container_width=True, column_config={
        'type': st.column_config.SelectboxColumn('Type', options=[PD, PL, 'Moment'], required=True)})
    top.plotly_chart(beam_fig(get_model()), use_container_width=True)
    if st.button('Check Determinacy →', type='primary'): S.step = 3; st.rerun()

def screen3():
    st.caption('Step 3 of 4')
    if st.button('← Back to Edit Beam'): S.step = 2; st.rerun()
    st.header('Static Determinacy & Stability Check'); m = get_model(); o = analyze(m); let = letters(m); u = UN[S.unit]
    st.plotly_chart(beam_fig(m), use_container_width=True)
    cnt = {'Pin': 2, 'Roller': 1, 'Fixed': 3, 'Guided': 2, 'Hinge': 0}
    st.dataframe(pd.DataFrame([dict(Station=let[min(let, key=lambda k: abs(k - x))], Support=t, **{f'x ({u["len"]})': g(x), 'r_i': cnt[t] if t != 'Hinge' else '-', 'c': 1 if t == 'Hinge' else 0}) for x, t in m['sup']]), hide_index=True)
    st.latex(r'r=\sum r_i=' + str(o['r']) + r'\qquad c=' + str(o['c']) + r'\qquad 3+c=' + str(o['eq']))
    st.latex(f"r = {o['r']}\\;{'>' if o['r'] > o['eq'] else '<' if o['r'] < o['eq'] else '='}\\;3+c = {o['eq']}")
    for t in o['msgs']: st.warning(t)
    if o['s'] != 'ok':
        st.error('We cannot proceed to calculation: This beam is statically indeterminate (or unstable). The Conjugate Beam Method only applies to statically determinate beams.')
        if st.button('← Modify Beam Supports'): S.step = 2; st.rerun()
    else:
        st.success('Statically Determinate & Stable (r = 3 + c)')
        if st.button('Next → Proceed to Conjugate Beam Calculation', type='primary'): S.step = 4; st.rerun()

def screen4():
    st.caption('Step 4 of 4'); m = get_model(); o = analyze(m)
    if o['s'] != 'ok': S.step = 3; st.rerun()
    c = st.columns([1, 1, 4])
    if c[0].button('← Back to Determinacy Check'): S.step = 3; st.rerun()
    if c[1].button('Start New Beam'): load_preset('Simply supported (UDL)'); S.sup = mk(['type', 'x'], []); S.loads = mk(['type', 'x1', 'x2', 'v1', 'v2'], []); S.step = 2; st.rerun()
    st.header('Conjugate Beam Calculation'); u = UN[S.unit]; let = letters(m); L = m['L']; sy = ' /EI' if S.sym else ''
    R, C = o['real'], o['conj']; rep = []
    def sec(t, lines):
        st.subheader(t)
        for l in lines: st.latex(l)
        rep.append((t, lines))
    st.plotly_chart(beam_fig(m), use_container_width=True)
    ei = ('Symbolic: solved with EI = 1, every θ and Δ is a coefficient of 1/EI.' if S.sym else f'EI = {g(m["EI"])} {u["EI"]}' + (f' (E·I = {g(S.E)} {u["E"]} × {g(S.I)} {u["I"]} × {g(u["k"])})' if S.eimode != 'Direct EI' else ''))
    st.info(ei); rep.append(('EI', [ei]))
    sec('1. Real beam reactions (equilibrium)', eq_tex(R, let))
    lines = []
    for p in R['pcs']:
        e = ei_at(m, (p['a'] + p['b']) / 2); lines.append(rf"{let[round(p['a'], 9)]}\to {let[round(p['b'], 9)]}:\; M(x)={ptex(p['M'])}\;,\;\; EI_i={g(e)}\;\Rightarrow\; \frac{{M}}{{EI}}={ptex(p['M'] / e)}")
    sec('2. M(x)/EI per segment (elastic load, up = +)', lines)
    st.subheader('3. Conjugate beam transformation')
    st.markdown('*If the real support allows a slope, the conjugate support must develop a shear; if it allows a displacement, it must develop a moment.*')
    cm = conj_map(m); lt = lambda x: let[min(let, key=lambda k: abs(k - x))]
    df = pd.DataFrame([dict(Real=f'{t} at {lt(x)}', Conjugate=(f"{ct} at {lt(x)}′" if ct else 'free end'), Rule=r) for x, t, ct, r in cm]); st.dataframe(df, hide_index=True, use_container_width=True)
    st.plotly_chart(beam_fig(m, pcs=R['pcs'], prime='′', cmap=cm, title='Conjugate beam loaded with M/EI'), use_container_width=True); rep.append(('3. Support transformation', [f"{r.Real} -> {r.Conjugate}: {r.Rule}" for r in df.itertuples()]))
    hs = sorted(x for x, t in m['sup'] if t in ('Pin', 'Roller') and 1e-9 < x < L - 1e-9)
    st.subheader('4. Conjugate beam spans (split at internal hinges)')
    cuts = [0.0, *hs, L]; rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        W = Mo = 0.0
        for p in R['pcs']:
            if p['a'] >= a - 1e-9 and p['b'] <= b + 1e-9:
                q = p['M'] / ei_at(m, (p['a'] + p['b']) / 2); Q = pint(q); T = pint(pmul(q, [0, 1])); W += pe(Q, p['b']) - pe(Q, p['a']); Mo += pe(T, p['b']) - pe(T, p['a'])
        vl, vr = pe(piece(C['pcs'], a)['V'], a), pe(piece(C['pcs'], b, -1)['V'], b)
        rows.append({'Span': f"{lt(a)}′{lt(b)}′", 'Elastic load W': g(W) + sy, 'Centroid x̄': g(Mo / W) if abs(W) > 1e-14 else '-', "V′ right of start": g(vl) + sy, "V′ left of end": g(vr) + sy})
    if hs: st.caption('Hinge shears (V′ on each side of a hinge) equal the slopes θ on each side of the interior support.')
    else: st.caption('No conjugate hinge: the conjugate beam is solved as one body.')
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True); rep.append(('4. Spans', [str(r) for r in rows]))
    sec('5. Conjugate beam equilibrium', eq_tex(C, let, '′'))
    sec('6. Piecewise integration: θ(x) = V′(x), Δ(x) = M′(x)', [rf"{let[round(p['a'], 9)]}\to {let[round(p['b'], 9)]}:\;\theta(x)={ptex(p['V'])}\;,\;\;\Delta(x)={ptex(p['M'])}" + (r'\;\;(\times 1/EI)' if S.sym else '') for p in C['pcs']])
    st.subheader('7. Target point: slope and deflection')
    opts = {f'{c} (x = {g(x)})': x for x, c in let.items()}; ch = st.selectbox('Station', [*opts, 'Custom x'])
    x = opts[ch] if ch != 'Custom x' else st.number_input(f'x ({u["len"]})', 0.0, float(L), 0.0, format='%g')
    pl, pr = piece(C['pcs'], x, -1), piece(C['pcs'], x); th, de = pe(pr['V'], x), pe(pr['M'], x)
    dd = de * u['df']; dstr = f'{g(dd)}{sy} {u["d"]}'
    t7 = [rf"\sum F_y=0\Rightarrow V'=\theta={g(th)}{sy}\ \text{{rad}}" + ('' if S.sym else rf"={g(np.degrees(th))}^\circ") + r'\quad' + (r'\circlearrowleft\ \text{counterclockwise}' if th > 0 else r'\circlearrowright\ \text{clockwise}'),
          rf"\sum M_{{cut}}=0\Rightarrow M'=\Delta={g(de)}{sy}\ \text{{{u['len']}}}={dstr}\quad" + (r'\uparrow\ \text{upward}' if de > 0 else r'\downarrow\ \text{downward}')]
    if abs(pe(pl['V'], x) - th) > 1e-12: t7.insert(1, rf"\text{{(slope jumps at the hinge: }}\theta_{{left}}={g(pe(pl['V'], x))}{sy},\ \theta_{{right}}={g(th)}{sy}\text{{)}}")
    sec(f'Result at x = {g(x)} {u["len"]}', t7)
    st.plotly_chart(curve_fig(m, C['pcs'], 'V', 'Slope θ(x)', 1.0, 'rad' + sy), use_container_width=True)
    st.plotly_chart(curve_fig(m, C['pcs'], 'M', 'Deflection Δ(x)', u['df'], u['d'] + sy), use_container_width=True)
    st.subheader('Shear and Moment Diagram?'); st.write('Would you like us to show the Shear and Moment Diagram of this beam?')
    y, n = st.columns(2)
    if y.button('Yes, Show V & M Diagrams'): S.showvm = True
    if n.button('No, Thanks'): S.showvm = False
    if S.showvm:
        st.plotly_chart(curve_fig(m, R['pcs'], 'V', 'Shear V(x)', 1.0, u['F']), use_container_width=True)
        st.plotly_chart(curve_fig(m, R['pcs'], 'M', 'Bending moment M(x)', 1.0, u['M']), use_container_width=True)
        st.latex(r'\\ '.join(rf"{let[round(p['a'], 9)]}\to {let[round(p['b'], 9)]}:\;V={ptex(p['V'])},\;M={ptex(p['M'])}" for p in R['pcs']))
    body = ''.join(f'<h3>{H.escape(t)}</h3>' + ''.join(f'<pre>{H.escape(l)}</pre>' for l in ls) for t, ls in rep)
    page = ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>Conjugate Beam Report</title><style>body{font:15px Georgia,serif;max-width:860px;margin:2em auto;padding:0 1em}'
            'pre{background:#f3f4f6;padding:6px 10px;white-space:pre-wrap}h3{border-bottom:1px solid #ccc}</style></head><body><h1>Conjugate Beam Solution Report</h1>'
            f'<p>Units: {H.escape(S.unit)}. Equations are shown as LaTeX source.</p>{body}</body></html>')
    d1, d2 = st.columns(2)
    d1.download_button('Download Solution Report (.html)', page, 'conjugate_beam_report.html', 'text/html'); d2.download_button('Download Solution Report (.txt)', '\n\n'.join(t + '\n' + '\n'.join(ls) for t, ls in rep), 'conjugate_beam_report.txt')

st.set_page_config(page_title='Conjugate Beam Solver', layout='wide')
{1: screen1, 2: screen2, 3: screen3, 4: screen4}[S.step]()
