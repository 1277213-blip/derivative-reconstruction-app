import streamlit as st
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Derivative Reconstruction App", layout="wide")

st.title("🧮 Derivative → Original Function Constructor")

st.markdown("""
This app reconstructs an **original function** from its **first or second derivative**  
using integration, initial conditions, and known zeros.

Graphs are vertically aligned to make relationships clear.
""")

# --------------------------------------------------
# Symbolic setup
# --------------------------------------------------
x = sp.symbols('x')

# --------------------------------------------------
# User inputs
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    derivative_type = st.selectbox(
        "Input type",
        ["First derivative f'(x)", "Second derivative f''(x)"]
    )

    derivative_input = st.text_input(
        "Enter the derivative function",
        value="2*x"
    )

with col2:
    x_min, x_max = st.slider(
        "x-range",
        -10.0, 10.0, (-5.0, 5.0)
    )

    resolution = st.slider(
        "Graph resolution",
        200, 2000, 800
    )

st.subheader("Initial Conditions (optional)")
ic_f = st.text_input("f(a) = b  (example: 0,1 → f(0)=1)", "")
ic_fp = st.text_input("f'(a) = b  (example: 1,0 → f'(1)=0)", "")

# --------------------------------------------------
# Parsing
# --------------------------------------------------
try:
    derivative_expr = sp.sympify(derivative_input)
except:
    st.error("Invalid derivative expression.")
    st.stop()

# --------------------------------------------------
# Integration logic
# --------------------------------------------------
C1, C2 = sp.symbols('C1 C2')

if derivative_type == "First derivative f'(x)":
    f_prime = derivative_expr
    f_expr = sp.integrate(f_prime, x) + C1
    f_double = sp.diff(f_prime, x)

else:
    f_double = derivative_expr
    f_prime = sp.integrate(f_double, x) + C1
    f_expr = sp.integrate(f_prime, x) + C2

# --------------------------------------------------
# Apply initial conditions
# --------------------------------------------------
equations = []

if ic_f:
    a, b = map(float, ic_f.split(","))
    equations.append(f_expr.subs(x, a) - b)

if ic_fp:
    a, b = map(float, ic_fp.split(","))
    equations.append(f_prime.subs(x, a) - b)

if equations:
    constants = sp.solve(equations, [C1, C2], dict=True)
    if constants:
        f_expr = f_expr.subs(constants[0])
        f_prime = f_prime.subs(constants[0])
        f_double = f_double.subs(constants[0])

# --------------------------------------------------
# Numeric functions
# --------------------------------------------------
f_func = sp.lambdify(x, f_expr, "numpy")
fp_func = sp.lambdify(x, f_prime, "numpy")
fpp_func = sp.lambdify(x, f_double, "numpy")

xs = np.linspace(x_min, x_max, resolution)

# --------------------------------------------------
# Critical & inflection points
# --------------------------------------------------
crit_points = []
infl_points = []

try:
    crit_points = [float(p) for p in sp.solve(f_prime, x) if p.is_real]
except:
    pass

try:
    infl_points = [float(p) for p in sp.solve(f_double, x) if p.is_real]
except:
    pass

# --------------------------------------------------
# Plotting
# --------------------------------------------------
fig, axes = plt.subplots(
    3, 1, figsize=(10, 10), sharex=True,
    gridspec_kw={"hspace": 0.15}
)

axes[0].plot(xs, f_func(xs))
axes[0].set_ylabel("f(x)")
axes[0].set_title("Original Function")

axes[1].plot(xs, fp_func(xs))
axes[1].set_ylabel("f'(x)")
axes[1].set_title("First Derivative")

axes[2].plot(xs, fpp_func(xs))
axes[2].set_ylabel("f''(x)")
axes[2].set_title("Second Derivative")

# --------------------------------------------------
# Dashed connectors
# --------------------------------------------------
for cp in crit_points:
    if x_min <= cp <= x_max:
        y0 = f_func(cp)
        axes[0].axvline(cp, linestyle="dashed", alpha=0.6)
        axes[1].axvline(cp, linestyle="dashed", alpha=0.6)

for ip in infl_points:
    if x_min <= ip <= x_max:
        axes[0].axvline(ip, linestyle="dotted", alpha=0.6)
        axes[2].axvline(ip, linestyle="dotted", alpha=0.6)

axes[2].set_xlabel("x")
st.pyplot(fig)

# --------------------------------------------------
# Symbolic output
# --------------------------------------------------
st.subheader("Symbolic Results")

st.latex(f"f(x) = {sp.latex(f_expr)}")
st.latex(f"f'(x) = {sp.latex(f_prime)}")
st.latex(f"f''(x) = {sp.latex(f_double)}")
