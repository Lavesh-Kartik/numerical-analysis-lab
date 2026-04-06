import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import sympy as sp
from logic import parse_equation, RootFinder, Interpolator

st.set_page_config(page_title="Refined Convergence", layout="wide", initial_sidebar_state="expanded")

with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

PANEL_H = 580  # consistent scrollable panel height

st.markdown("<div class='fade-in'>", unsafe_allow_html=True)
st.markdown("<h1 class='main-title'>Numerical Analysis Lab</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Professional Suite for Root-Finding & Interpolation</p>", unsafe_allow_html=True)

# ─── SIDEBAR ───
with st.sidebar:
    st.markdown("<h3 style='color:#b8972e; font-weight:300; margin-top:0;'>Action Protocol</h3>", unsafe_allow_html=True)
    st.info(
        "**Quick start:**\n\n"
        "1. **Root-Finding** — Enter f(x), pick an algorithm, "
        "press *Evaluate*, then scrub the timeline.\n\n"
        "2. **Interpolation** — Enter points manually or generate "
        "from f(x). Evaluate P(x) at any value.\n\n"
        "3. **Theory** — Browse the mathematical foundations."
    )
    st.markdown("<h3 style='color:#b8972e; font-weight:300; margin-top:15px;'>Global Constraints</h3>", unsafe_allow_html=True)
    max_iter = st.slider("Iteration Cap", 5, 500, 100)
    tol = st.number_input("Tolerance", value=1e-8, format="%e")

tab1, tab2, tab3 = st.tabs(["Root-Finding Engine", "Interpolation Constructor", "Theory & Topologies"])

# ─── HELPERS ───
def get_method_inputs(method_name, key_suffix=""):
    data = {}
    if method_name in ["Bisection", "Regula Falsi"]:
        c1, c2 = st.columns(2)
        data['a'] = c1.number_input("Bracket a", value=1.0, key=f"a_{key_suffix}")
        data['b'] = c2.number_input("Bracket b", value=2.0, key=f"b_{key_suffix}")
    elif method_name == "Newton-Raphson":
        data['x0'] = st.number_input("Guess (x0)", value=1.5, key=f"nr_x0_{key_suffix}")
    elif method_name == "Secant":
        c1, c2 = st.columns(2)
        data['x0'] = c1.number_input("x0", value=1.0, key=f"sx_{key_suffix}")
        data['x1'] = c2.number_input("x1", value=2.0, key=f"sy_{key_suffix}")
    elif method_name == "Fixed-Point":
        data['x0'] = st.number_input("Guess (x0)", value=1.0, key=f"fx_{key_suffix}")
        data['gx'] = st.text_input("g(x)", value="(x+2)**(1/3)", key=f"gxi_{key_suffix}")
    return data

def run_method(finder, method, data):
    if method == "Bisection": return finder.bisection(data['a'], data['b'])
    if method == "Regula Falsi": return finder.regula_falsi(data['a'], data['b'])
    if method == "Newton-Raphson": return finder.newton_raphson(data['x0'])
    if method == "Secant": return finder.secant(data['x0'], data['x1'])
    if method == "Fixed-Point":
        _, valid, _ = parse_equation(data['gx'])
        return finder.fixed_point(data['x0'], data['gx']) if valid else {"error": "Invalid g(x)"}

def style_fig(fig):
    fig.update_layout(
        uirevision="constant", transition_duration=500,
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#A0A0A0'),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False, showspikes=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False, showspikes=False),
        hovermode="closest"
    )
    return fig

def get_frame_data(method, step_data, f_eval, x_vals, y_vals):
    traces = [go.Scatter(x=x_vals, y=y_vals, mode='lines', name='f(x)', line=dict(color='rgba(200,200,200,0.5)', width=3))]
    if not step_data:
        return traces
    if method in ["Bisection", "Regula Falsi"]:
        a, b = step_data['a'], step_data['b']
        fm, fM = f_eval(a), f_eval(b)
        traces.append(go.Scatter(x=[a, a], y=[fm, 0], mode="lines", name="a bound", line=dict(color="#FF4B4B", width=2, dash="dash")))
        traces.append(go.Scatter(x=[b, b], y=[fM, 0], mode="lines", name="b bound", line=dict(color="#2E9AFE", width=2, dash="dash")))
        traces.append(go.Scatter(x=[step_data['c']], y=[0], mode="markers", name=f"c={step_data['c']:.4f}", marker=dict(color="#b8972e", size=12)))
        if method == "Regula Falsi":
            traces.append(go.Scatter(x=[a, b], y=[fm, fM], mode="lines", name="Secant Projection", line=dict(color="#b8972e", width=2)))
    elif method == "Newton-Raphson":
        x_curr, fx_curr = step_data['x'], step_data['fx']
        x_next = step_data.get('x_next', x_curr)
        traces.append(go.Scatter(x=[x_curr, x_next], y=[fx_curr, 0], mode="lines", name="Tangent", line=dict(color="#FF4B4B", width=2)))
        traces.append(go.Scatter(x=[x_curr, x_curr], y=[0, fx_curr], mode="lines", hoverinfo="none", line=dict(color="rgba(200,200,200,0.3)", width=1, dash="dot")))
        traces.append(go.Scatter(x=[x_next], y=[0], mode="markers", name=f"x={x_next:.4f}", marker=dict(color="#b8972e", size=12)))
    elif method == "Secant":
        x0, x1, x_next = step_data['x0'], step_data['x1'], step_data['x_next']
        f0, f1 = step_data['f0'], step_data['f1']
        traces.append(go.Scatter(x=[x0, x1, x_next], y=[f0, f1, 0], mode="lines", name="Secant Line", line=dict(color="#2E9AFE", width=2)))
        traces.append(go.Scatter(x=[x_next], y=[0], mode="markers", name=f"x={x_next:.4f}", marker=dict(color="#b8972e", size=12)))
    elif method == "Fixed-Point":
        x_next = step_data['x_next']
        traces.append(go.Scatter(x=[x_next], y=[0], mode="markers", name=f"x={x_next:.4f}", marker=dict(color="#b8972e", size=12)))
    return traces

def create_animated_plot(history, method, f_eval, x_range):
    x_vals = np.linspace(x_range[0], x_range[1], 500)
    y_vals = [f_eval(v) for v in x_vals]
    initial_data = get_frame_data(method, history[0] if history else None, f_eval, x_vals, y_vals)
    fig = go.Figure(data=initial_data)
    fig.add_hline(y=0, line_dash="solid", line_color="rgba(192,192,192,0.4)", layer="below")

    frames, slider_steps = [], []
    for i, step in enumerate(history):
        name = str(i)
        frames.append(go.Frame(data=get_frame_data(method, step, f_eval, x_vals, y_vals), name=name))
        slider_steps.append(dict(
            args=[[name], dict(mode="immediate", transition=dict(duration=300), frame=dict(duration=300, redraw=True))],
            label=str(i + 1), method="animate"
        ))
    fig.frames = frames

    v_y = [y for y in y_vals if not np.isnan(y) and not np.isinf(y)]
    if v_y:
        bnd = max(abs(np.nanmin(v_y)), abs(np.nanmax(v_y)))
        y_axis_range = [-bnd * 1.1, bnd * 1.1] if bnd > 0 else [-10, 10]
    else:
        y_axis_range = [-10, 10]

    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#A0A0A0'),
        margin=dict(l=0, r=0, t=10, b=10),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False, range=list(x_range)),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', zeroline=False, range=y_axis_range),
        hovermode="closest",
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.0, y=-0.15, xanchor="left", yanchor="top",
            buttons=[
                dict(label="► Play", method="animate",
                     args=[None, dict(frame=dict(duration=800, redraw=True), transition=dict(duration=400), fromcurrent=True, mode="immediate")]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
            ]
        )],
        sliders=[dict(
            active=0, yanchor="top", xanchor="left",
            currentvalue=dict(font=dict(size=12), prefix="Iteration: ", visible=True, xanchor="right"),
            transition=dict(duration=300, easing="cubic-in-out"),
            pad=dict(b=10, t=50), len=0.85, x=0.15, y=-0.15,
            steps=slider_steps
        )]
    )
    return fig

def round_expr(expr, n=4):
    return expr.xreplace({v: round(v, n) for v in expr.atoms(sp.Float)})

# ══════════════════════════════════════════════════════════
# TAB 1 — ROOT-FINDING ENGINE
# ══════════════════════════════════════════════════════════
with tab1:
    col_input, col_view = st.columns([1.5, 2.3], gap="large")

    with col_input:
        with st.container(height=PANEL_H, border=False):
            eq_input = st.text_input("Define f(x):", value="x**3 - x - 2")
            expr, valid, msg = parse_equation(eq_input)
            if valid:
                st.latex("f(x) = " + sp.latex(expr))
                mode = st.radio("Framework", ["Single Geometry", "Multi-Race Convergence"], horizontal=False)

                if mode == "Single Geometry":
                    st.markdown("---")
                    method = st.selectbox("Algorithm", ["Bisection", "Regula Falsi", "Newton-Raphson", "Secant", "Fixed-Point"])
                    input_data = get_method_inputs(method, "single")
                    compute = st.button("Evaluate Geometry", use_container_width=True)
                else:
                    st.markdown("---")
                    methods = st.multiselect("Algorithms to Race",
                        ["Bisection", "Regula Falsi", "Newton-Raphson", "Secant", "Fixed-Point"],
                        default=["Bisection", "Newton-Raphson"])
                    inputs_dict = {}
                    for m in methods:
                        inputs_dict[m] = get_method_inputs(m, f"mc_{m}")
                    compute_race = st.button("Initiate Race", use_container_width=True)
            else:
                st.error(msg)

    with col_view:
        with st.container(height=PANEL_H, border=False):
            if valid:
                if mode == "Single Geometry":
                    if compute:
                        finder = RootFinder(expr, max_iter=max_iter, tol=tol)
                        res = run_method(finder, method, input_data)
                        st.session_state['res_sg'] = res
                        st.session_state['method_sg'] = method
                        if method in ["Bisection", "Regula Falsi"]:
                            span = max(abs(input_data['b'] - input_data['a']), 1)
                            st.session_state['x_range_sg'] = [min(input_data['a'], input_data['b']) - span,
                                                              max(input_data['a'], input_data['b']) + span]
                        elif method in ["Newton-Raphson", "Fixed-Point"]:
                            st.session_state['x_range_sg'] = [input_data['x0'] - 2, input_data['x0'] + 2]
                        elif method == "Secant":
                            span = max(abs(input_data['x1'] - input_data['x0']), 1)
                            st.session_state['x_range_sg'] = [min(input_data['x0'], input_data['x1']) - span,
                                                              max(input_data['x0'], input_data['x1']) + span]

                    if 'res_sg' in st.session_state and st.session_state.get('method_sg') == method:
                        res = st.session_state['res_sg']
                        if res.get("error"):
                            st.error(res["error"])
                        else:
                            st.success(f"Root at x = **{res['root']:.10f}**")
                            history = res['history']
                            finder = RootFinder(expr)
                            fig = create_animated_plot(history, method, finder._evaluate, st.session_state['x_range_sg'])
                            st.plotly_chart(fig, use_container_width=True)
                            st.dataframe(pd.DataFrame(history), use_container_width=True)

                elif mode == "Multi-Race Convergence":
                    if 'compute_race' in locals() and compute_race and methods:
                        finder = RootFinder(expr, max_iter=max_iter, tol=tol)
                        fig = go.Figure()
                        colors = px.colors.qualitative.Plotly
                        for i, m in enumerate(methods):
                            res = run_method(finder, m, inputs_dict[m])
                            if res.get("error"):
                                st.error(f"{m}: {res['error']}")
                            else:
                                st.success(f"[{m}] root = {res['root']:.8f}  ({len(res['history'])} iters)")
                                df = pd.DataFrame(res['history'])
                                fig.add_trace(go.Scatter(x=df['iter'], y=df['error'], mode='lines+markers', name=m,
                                                         line=dict(color=colors[i % len(colors)], width=3)))
                        fig.update_layout(
                            uirevision="constant", transition_duration=500,
                            title="Error Decay — Log Scale",
                            yaxis_type="log", xaxis_title="Iterations", yaxis_title="Absolute Error",
                            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#A0A0A0'),
                            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                            hovermode="closest"
                        )
                        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════
# TAB 2 — INTERPOLATION CONSTRUCTOR
# ══════════════════════════════════════════════════════════
with tab2:
    ci1, ci2 = st.columns([1.5, 2.3], gap="large")

    with ci1:
        with st.container(height=PANEL_H, border=False):
            input_mode = st.radio("Data Source", ["Manual Points", "Generate from f(x)"], horizontal=True)

            if input_mode == "Manual Points":
                n_points = st.number_input("Number of points", min_value=3, max_value=20, value=5)
                if 'interp_data' not in st.session_state or len(st.session_state['interp_data']) != n_points:
                    x_pts = np.arange(1, n_points + 1, dtype=float)
                    y_pts = np.array([float((i - 3) ** 2 + i * 0.5) for i in x_pts])
                    st.session_state['interp_data'] = pd.DataFrame({"X": x_pts, "Y": y_pts})
                edited_df = st.data_editor(st.session_state['interp_data'], num_rows="dynamic", use_container_width=True)
            else:
                fx_str = st.text_input("f(x) =", value="sin(x)", key="interp_fx")
                c_a, c_b = st.columns(2)
                x_min = c_a.number_input("x min", value=0.0, key="interp_xmin")
                x_max = c_b.number_input("x max", value=6.0, key="interp_xmax")
                n_sample = st.slider("Sample points", 3, 20, 6, key="interp_nsamp")

                fx_expr, fx_valid, fx_msg = parse_equation(fx_str)
                if fx_valid:
                    st.latex("f(x) = " + sp.latex(fx_expr))
                    x_sym = sp.Symbol('x')
                    f_lam = sp.lambdify(x_sym, fx_expr, modules=["numpy"])
                    x_pts = np.linspace(x_min, x_max, n_sample)
                    try:
                        y_pts = np.array([float(f_lam(v)) for v in x_pts])
                        edited_df = pd.DataFrame({"X": x_pts, "Y": np.round(y_pts, 6)})
                        st.dataframe(edited_df, use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.error(f"Evaluation error: {e}")
                        edited_df = None
                else:
                    st.error(fx_msg)
                    edited_df = None

            st.markdown("---")
            method_int = st.selectbox("Polynomial Method", ["Lagrange", "Newton Divided Difference", "Newton Forward Difference", "Newton Backward Difference"])

            st.markdown("---")
            st.markdown("<p style='color:#b8972e; font-weight:500; margin-bottom:5px;'>Evaluate P(x) at:</p>", unsafe_allow_html=True)
            eval_x = st.number_input("X =", value=2.5, key="eval_x_val", label_visibility="collapsed")

    with ci2:
        with st.container(height=PANEL_H, border=False):
            if edited_df is not None and len(edited_df) >= 2:
                x_col = edited_df['X'].values.astype(float)
                y_col = edited_df['Y'].values.astype(float)

                if len(set(x_col)) != len(x_col):
                    st.warning("X values must be distinct.")
                else:
                    poly = Interpolator.lagrange(x_col, y_col)
                    try:
                        rounded_poly = sp.simplify(round_expr(poly, 4))
                        st.latex("P(x) = " + sp.latex(rounded_poly))
                    except Exception:
                        st.latex("P(x) = " + sp.latex(poly))

                    # Difference table
                    if "Difference" in method_int:
                        if "Divided" in method_int:
                            coef = Interpolator.divided_difference(x_col, y_col)
                        elif "Forward" in method_int:
                            coef = Interpolator.forward_difference(y_col)
                        elif "Backward" in method_int:
                            coef = Interpolator.backward_difference(y_col)
                        st.caption(f"{method_int} Table")
                        st.dataframe(pd.DataFrame(coef).replace(0, np.nan).dropna(how='all', axis=1), use_container_width=True)

                    # Chart
                    if poly is not None:
                        x_sym = sp.Symbol('x')
                        f_poly = sp.lambdify(x_sym, poly, 'numpy')
                        x_range = np.linspace(min(x_col) - 1, max(x_col) + 1, 300)
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=x_range, y=[f_poly(v) for v in x_range], mode="lines", name="P(x)",
                                                 line=dict(color="#b8972e", width=2)))
                        fig.add_trace(go.Scatter(x=x_col, y=y_col, mode="markers", name="Data Points",
                                                 marker=dict(color="#2E9AFE", size=10)))

                        # If generating from f(x), overlay the original function as reference
                        if input_mode == "Generate from f(x)" and fx_valid:
                            x_dense = np.linspace(min(x_col) - 1, max(x_col) + 1, 300)
                            try:
                                y_orig = [float(f_lam(v)) for v in x_dense]
                                fig.add_trace(go.Scatter(x=x_dense, y=y_orig, mode="lines", name="f(x) original",
                                                         line=dict(color="rgba(255,255,255,0.25)", width=2, dash="dot")))
                            except Exception:
                                pass

                        # Mark eval point
                        try:
                            eval_y = float(f_poly(eval_x))
                            fig.add_trace(go.Scatter(x=[eval_x], y=[eval_y], mode="markers",
                                                     name=f"P({eval_x})",
                                                     marker=dict(color="#FF4B4B", size=12, symbol="diamond")))
                        except Exception:
                            eval_y = None

                        st.plotly_chart(style_fig(fig), use_container_width=True)

                        # Evaluation result
                        if eval_y is not None:
                            st.markdown(
                                f"<div class='eval-result'>"
                                f"P({eval_x}) = <span class='val'>{eval_y:.8f}</span>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                            if input_mode == "Generate from f(x)" and fx_valid:
                                try:
                                    true_y = float(f_lam(eval_x))
                                    err = abs(true_y - eval_y)
                                    st.markdown(
                                        f"<div class='eval-result'>"
                                        f"f({eval_x}) = <span class='val'>{true_y:.8f}</span> &nbsp;·&nbsp; "
                                        f"Error = <span class='val'>{err:.2e}</span>"
                                        f"</div>",
                                        unsafe_allow_html=True
                                    )
                                except Exception:
                                    pass

# ══════════════════════════════════════════════════════════
# TAB 3 — THEORY & TOPOLOGIES
# ══════════════════════════════════════════════════════════
with tab3:
    col_t1, col_t2 = st.columns(2, gap="large")

    with col_t1:
        with st.container(height=PANEL_H, border=False):
            # ── Bisection ──
            with st.container(border=True):
                st.markdown("### Bisection Method")
                st.markdown("A bracketing algorithm founded on the **Intermediate Value Theorem**. "
                            "Given a continuous function with $f(a) \\cdot f(b) < 0$, a root is guaranteed "
                            "to exist within $[a, b]$.")
                st.latex(r"c_n = \frac{a_n + b_n}{2}")
                st.markdown(
                    "**Convergence:** Linear — error halves every iteration.\n\n"
                    "**Absolute error bound after $n$ iterations:**"
                )
                st.latex(r"|p_n - p| \le \frac{b - a}{2^n}")
                st.markdown(
                    "**Strengths:** Unconditional convergence guarantee under IVT conditions. "
                    "Robust against irregular curvatures and discontinuities in the derivative.\n\n"
                    "**Weaknesses:** Ignores the shape of $f(x)$ entirely — convergence is slow "
                    "compared to methods that exploit derivative or secant information. "
                    "Requires $n \\approx 3.32 \\cdot d$ iterations to gain $d$ decimal digits of accuracy."
                )

            # ── Secant ──
            with st.container(border=True):
                st.markdown("### Secant Method")
                st.markdown("An open method that approximates the derivative using a finite difference "
                            "from two prior iterates, forming a secant line through $(x_{n-1}, f(x_{n-1}))$ "
                            "and $(x_n, f(x_n))$.")
                st.latex(r"x_{n+1} = x_n - f(x_n) \left[ \frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})} \right]")
                st.markdown("**Convergence:** Superlinear at rate $\\varphi \\approx 1.618$ (the Golden Ratio).")
                st.latex(r"e_{n+1} \approx C \cdot e_n^{1.618}")
                st.markdown(
                    "**Strengths:** Nearly as fast as Newton-Raphson without requiring an analytical "
                    "derivative — ideal for black-box functions or expensive gradient computations.\n\n"
                    "**Weaknesses:** Two initial guesses required. Not bracket-safe — the iterates can "
                    "diverge if the function is highly oscillatory. No built-in convergence guarantee."
                )

            # ── Lagrange ──
            with st.container(border=True):
                st.markdown("### Lagrange Interpolation")
                st.markdown("Constructs a polynomial of degree $\\le (n-1)$ that passes exactly through "
                            "$n$ data points by forming a weighted sum of basis polynomials $L_j(x)$.")
                st.latex(r"P(x) = \sum_{j=0}^{k} y_j L_j(x)")
                st.latex(r"L_j(x) = \prod_{\substack{0 \le m \le k \\ m \neq j}} \frac{x - x_m}{x_j - x_m}")
                st.markdown(
                    "**Strengths:** Conceptually elegant — no system of equations to solve. "
                    "Works for arbitrary (non-equispaced) node distributions.\n\n"
                    "**Weaknesses:** Suffers from **Runge's Phenomenon** on equispaced nodes with high degree. "
                    "Adding a single new point forces complete recomputation. "
                    "Computational cost is $O(n^2)$ per evaluation."
                )

    with col_t2:
        with st.container(height=PANEL_H, border=False):
            # ── Newton-Raphson ──
            with st.container(border=True):
                st.markdown("### Newton-Raphson Method")
                st.markdown("An open method exploiting the tangent line at the current iterate to project "
                            "toward the root. The fastest standard scalar method when $f'(x)$ is available.")
                st.latex(r"x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}")
                st.markdown("**Convergence:** Quadratic — correct digits roughly double per iteration.")
                st.latex(r"e_{n+1} \approx \frac{1}{2} \cdot \frac{f''(p)}{f'(p)} \cdot e_n^2")
                st.markdown(
                    "**Strengths:** Extremely fast convergence near the root. Extends naturally to "
                    "multi-dimensional systems via the Jacobian inverse.\n\n"
                    "**Weaknesses:** Requires explicit computation of $f'(x)$. "
                    "Diverges if $f'(x_n) = 0$ (horizontal tangent) or if the initial guess lies "
                    "outside the basin of attraction. Sensitive to inflection points and saddle regions."
                )

            # ── Regula Falsi ──
            with st.container(border=True):
                st.markdown("### Regula Falsi (False Position)")
                st.markdown("A hybrid method combining bracketing safety with secant-line intelligence. "
                            "Uses a linear interpolant between endpoints to estimate the root while "
                            "maintaining the sign-change bracket.")
                st.latex(r"c_n = b_n - f(b_n) \left[ \frac{b_n - a_n}{f(b_n) - f(a_n)} \right]")
                st.markdown(
                    "**Convergence:** Linear, but typically much faster than pure Bisection on smooth curves.\n\n"
                    "**Strengths:** Guaranteed convergence (bracket is never lost). "
                    "Leverages function values for smarter midpoint selection.\n\n"
                    "**Weaknesses:** Susceptible to **stagnation** — on highly concave/convex curves, "
                    "one bracket endpoint can freeze indefinitely, causing asymptotic creep toward the root "
                    "from only one side (the \"stagnant bound\" failure mode)."
                )

            # ── Fixed-Point ──
            with st.container(border=True):
                st.markdown("### Fixed-Point Iteration")
                st.markdown("Reformulates $f(x) = 0$ into $x = g(x)$ and iterates the map. "
                            "Convergence depends entirely on the contraction properties of $g$.")
                st.latex(r"x_{n+1} = g(x_n)")
                st.markdown("**Convergence condition** (Banach Fixed-Point Theorem):")
                st.latex(r"|g'(x)| < 1 \quad \forall\, x \in [a, b]")
                st.markdown(
                    "**Convergence:** Typically linear. Rate governed by $|g'(p)|$ at the fixed point.\n\n"
                    "**Strengths:** Simple to implement. Useful for studying iterative stability and "
                    "contraction mapping theory.\n\n"
                    "**Weaknesses:** The choice of $g(x)$ is not unique — poor reformulations diverge. "
                    "No universal algorithm exists for selecting an optimal $g$. "
                    "Convergence is slower than Newton-Raphson in most practical cases."
                )

            # ── Newton Divided Differences ──
            with st.container(border=True):
                st.markdown("### Newton Divided Differences")
                st.markdown("Builds the interpolating polynomial incrementally using a recursive divided "
                            "difference table — efficient when new data points are added.")
                st.latex(r"P(x) = f[x_0] + \sum_{k=1}^{n} f[x_0, \ldots, x_k] \prod_{j=0}^{k-1}(x - x_j)")
                st.latex(r"f[x_i, x_{i+1}] = \frac{f[x_{i+1}] - f[x_i]}{x_{i+1} - x_i}")
                st.markdown(
                    "**Strengths:** Adding a new point only requires computing one new column in the "
                    "difference table — $O(n)$ incremental cost. Works on arbitrary node spacing.\n\n"
                    "**Weaknesses:** Shares the same Runge instability as Lagrange for high-degree "
                    "polynomials on equispaced nodes. Accumulates rounding errors in the difference table."
                )

st.markdown("</div>", unsafe_allow_html=True)
