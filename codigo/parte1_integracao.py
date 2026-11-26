"""TC4 parte 1: integração numérica (exercícios do livro de Kharab e Guenther)."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from metodos import nos, simpson, simpson_38, trapezio

PASTA_FIG = Path(__file__).resolve().parent.parent / "figuras"
PASTA_FIG.mkdir(exist_ok=True)
VIRGULA = FuncFormatter(lambda v, pos: f"{v:g}".replace(".", ","))


def linha():
    print("=" * 70)


# ------------------------------------------------------------ Exercício 1
linha()
print("Exercício 1: trapézio composto, n = 30")
f1 = lambda x: x**4 - 3 * x**3 + 2 * x**2 - 3
exato1 = 175 / 12
for n in (30, 60):
    x, h = nos(-2, 3, n)
    T = trapezio(f1(x), h)
    print(f"  n = {n:3d}  h = {h:.6f}  T = {T:.8f}  erro T - I = {T - exato1:.8f}"
          f"  erro relativo = {abs(T - exato1) / exato1:.4%}")
# cota do erro: (b - a)/12 h^2 max|f''|, com f''(x) = 12x^2 - 18x + 4
xx = np.linspace(-2, 3, 100001)
d2 = 12 * xx**2 - 18 * xx + 4
h = 5 / 30
print(f"  exato = 175/12 = {exato1:.8f}")
print(f"  f'' em [-2, 3]: min = {d2.min():.4f}, max = {d2.max():.4f}")
print(f"  cota (b-a)/12 h^2 max|f''| = {5 / 12 * h**2 * np.abs(d2).max():.6f}")
x, h = nos(-2, 3, 30)
T30 = trapezio(f1(x), h)
# I - T = -(b-a)/12 h^2 f''(xi)  ->  valor de f''(xi) que fecha a conta
print(f"  f''(xi) que fecha a fórmula do erro: {(T30 - exato1) * 12 / (5 * h**2):.4f}")
print(f"  f'' < 0 só entre x = {(18 - math.sqrt(132)) / 24:.3f} e x = {(18 + math.sqrt(132)) / 24:.3f}")

# ------------------------------------------------------------ Exercício 2
linha()
print("Exercício 2: f(x) = exp(-x^2) em [0, 1], trapézio com h = 0,25")
f2 = lambda x: np.exp(-x**2)
x, h = nos(0, 1, 4)
y = f2(x)
for xi, yi in zip(x, y):
    print(f"  x = {xi:.2f}  f(x) = {yi:.6f}")
T2 = trapezio(y, h)
ref2 = math.sqrt(math.pi) / 2 * math.erf(1)
S_slide = simpson(f2(np.array([0, 0.5, 1.0])), 0.5)
print(f"  T(h = 0,25) = {T2:.7f}")
print(f"  referência (sqrt(pi)/2 erf(1)) = {ref2:.7f}")
print(f"  erro T - I = {T2 - ref2:.7f}  ({abs(T2 - ref2) / ref2:.3%})")
print(f"  cota (b-a)/12 h^2 max|f''| = {1 / 12 * h**2 * 2:.5f}  (max|f''| = 2, em x = 0)")
print(f"  Simpson simples do exemplo 9.2.4 do slide: {S_slide:.7f}"
      f"  erro = {S_slide - ref2:.7f}")

# ------------------------------------------------------------ Exercício 3
linha()
print("Exercício 3: Simpson em [1, 2] de 2x^5 + 5x^3 - 3x + 1")
f3 = lambda x: 2 * x**5 + 5 * x**3 - 3 * x + 1
exato3 = 145 / 4
for n in (2, 4, 8):
    x, h = nos(1, 2, n)
    S = simpson(f3(x), h)
    print(f"  n = {n}  h = {h:.4f}  S = {S:.7f}  erro S - I = {S - exato3:.7f}")
x, h = nos(1, 2, 2)
print(f"  f(1) = {f3(1.0):.4f}  f(1,5) = {f3(1.5):.4f}  f(2) = {f3(2.0):.4f}")
print(f"  exato = 145/4 = {exato3}")
# erro de Simpson simples: -h^5/90 f''''(eta), com f''''(x) = 240 x
eta = (simpson(f3(x), h) - exato3) / (h**5 / 90) / 240
print(f"  eta que fecha a fórmula do erro: {eta:.4f}")

# ------------------------------------------------------------ Exercício 4
linha()
print("Exercício 4: integral de 1/(4 + sen 20x) em [0, pi], Simpson")
f4 = lambda x: 1 / (4 + np.sin(20 * x))
exato4 = math.pi / math.sqrt(15)
print(f"  exato = pi/sqrt(15) = {exato4:.8f}")
x, h = nos(0, math.pi, 2000)
print(f"  conferência com Simpson n = 2000: {simpson(f4(x), h):.10f}"
      f"  (diferença {abs(simpson(f4(x), h) - exato4):.1e})")
res4 = {}
for n in (10, 20, 30, 40, 60, 80, 120):
    x, h = nos(0, math.pi, n)
    S = simpson(f4(x), h)
    res4[n] = S
    print(f"  n = {n:3d}  S = {S:.8f}  erro = {S - exato4:+.2e}"
          f"  pontos por período = {n / 10:.0f}")
x, h = nos(0, math.pi, 30)
print("  valores distintos de f nos nós, n = 30:",
      sorted(set(float(v) for v in np.round(f4(x), 6))))

fig, ax = plt.subplots(figsize=(9, 3.2))
xx = np.linspace(0, math.pi / 5, 2000)
ax.plot(xx, f4(xx), color="0.3", lw=1.2, label=r"$f(x) = 1/(4 + \mathrm{sen}\,20x)$")
for n, mk, cor in ((10, "s", "C3"), (20, "o", "C1"), (30, "^", "C0")):
    x, _ = nos(0, math.pi, n)
    x = x[x <= math.pi / 5 + 1e-12]
    ax.plot(x, f4(x), mk, color=cor, ms=7, mfc="none", mew=1.5, label=f"nós, n = {n}")
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_xlim(0, math.pi / 5)
ax.set_ylim(0.19, 0.345)
ax.xaxis.set_major_formatter(VIRGULA)
ax.yaxis.set_major_formatter(VIRGULA)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig(PASTA_FIG / "parte1_ex4_nos.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------ Exercício 5
linha()
print("Exercício 5: distância do corredor (Simpson, h = 0,5 s)")
v = [0, 4.66, 7.72, 8.76, 9.72, 10.10, 10.53, 10.77, 10.91]
d_s = simpson(v, 0.5)
d_t = trapezio(v, 0.5)
print(f"  Simpson: d = {d_s:.4f} m")
print(f"  trapézio (comparação): d = {d_t:.4f} m  diferença = {d_s - d_t:.4f} m")
print(f"  velocidade média = {d_s / 4:.4f} m/s")

# ------------------------------------------------------------ Exercício 6
linha()
print("Exercício 6: temperatura média do rio entre 9h e 16h (h = 1 h)")
T = [75.3, 77.0, 83.2, 84.8, 86.5, 86.4, 81.1, 78.6]
# conferência da regra 3/8: integra x^3 em [0, 3] sem erro (exato 81/4)
print(f"  teste da regra 3/8 com x^3 em [0, 3]: {simpson_38([0, 1, 8, 27], 1)} (exato 20.25)")
# 8 leituras = 7 subintervalos (ímpar): Simpson 1/3 em 4 subintervalos e
# 3/8 nos outros 3
I_a = simpson(T[0:5], 1) + simpson_38(T[4:8], 1)     # 1/3 em 9-13, 3/8 em 13-16
I_b = simpson_38(T[0:4], 1) + simpson(T[3:8], 1)     # 3/8 em 9-12, 1/3 em 12-16
I_t = trapezio(T, 1)
for nome, I in (("1/3 em [9,13] + 3/8 em [13,16]", I_a),
                ("3/8 em [9,12] + 1/3 em [12,16]", I_b),
                ("trapézio (comparação)", I_t)):
    print(f"  {nome:32s} integral = {I:.4f}  T_med = {I / 7:.4f} F"
          f"  = {(I / 7 - 32) * 5 / 9:.3f} C")
print(f"  partes: Simpson 1/3 [9,13] = {simpson(T[0:5], 1):.4f}, "
      f"3/8 [13,16] = {simpson_38(T[4:8], 1):.4f}")
print(f"  partes: 3/8 [9,12] = {simpson_38(T[0:4], 1):.4f}, "
      f"Simpson 1/3 [12,16] = {simpson(T[3:8], 1):.4f}")
print(f"  média aritmética das 8 leituras = {np.mean(T):.4f} F")
