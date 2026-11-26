"""
TC4 - Parte 3: Aedes aegypti, sazonalidade e controle  --  arquivo-base completo
Todo numero do relatorio sai deste codigo.
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from metodos import gauss_pivoteamento, minimos_quadrados, newton

VIRGULA = FuncFormatter(lambda v, pos: f"{v:g}".replace(".", ","))
br = lambda v, casas=2: f"{v:.{casas}f}".replace(".", ",")   # 132.80 -> "132,80"

T0 = 70            # semana de inicio da soltura
OMEGA = 2 * np.pi / 52
L = 5.0            # limiar de baixo risco (ovos por armadilha)
T_MAX = 400        # fim do intervalo de busca das raizes

PASTA = Path(__file__).resolve().parent.parent
PASTA_FIG = PASTA / "figuras"
PASTA_FIG.mkdir(exist_ok=True)


def le_dados(arquivo):
    """Devolve (sem, imo, sem_gene, n, k). Semanas sem coleta NAO entram em sem/imo."""
    sem, imo, sg, n, k = [], [], [], [], []
    with open(arquivo) as f:
        for linha in csv.DictReader(f):
            s = int(linha["semana"])
            if linha["imo"] != "":
                sem.append(s); imo.append(float(linha["imo"]))
            if linha["k_gene"] != "":
                sg.append(s); n.append(int(linha["n_amostra"])); k.append(int(linha["k_gene"]))
    return (np.array(sem, float), np.array(imo), np.array(sg, float),
            np.array(n, float), np.array(k, float))


def linha():
    print("=" * 70)


t, y, tg, n, k = le_dados(PASTA / "aedes_dados.csv")
print(f"{len(t)} semanas com IMO; {len(tg)} amostras geneticas")
print("semanas sem coleta:", sorted(set(range(1, 157)) - set(t.astype(int))))

# =====================================================================
# Questao 1: sazonalidade antes da soltura
# =====================================================================
linha()
print("Questao 1")
antes = t < T0
ta, ya = t[antes], y[antes]
X = np.column_stack([np.ones_like(ta), np.cos(OMEGA * ta), np.sin(OMEGA * ta)])
XtX, Xty = X.T @ X, X.T @ ya
a = gauss_pivoteamento(XtX, Xty)
a_lstsq = np.linalg.lstsq(X, ya, rcond=None)[0]
a0, a1, a2 = a
print(f"  semanas usadas: {len(ta)} (de {int(ta.min())} a {int(ta.max())})")
print("  X^T X =\n", np.array2string(XtX, precision=4, suppress_small=True))
print("  X^T y =", np.array2string(Xty, precision=4))
print(f"  numero de condicao de X^T X: {np.linalg.cond(XtX):.3f}")
print(f"  Gauss: a0 = {a0:.6f}  a1 = {a1:.6f}  a2 = {a2:.6f}")
print(f"  lstsq: a0 = {a_lstsq[0]:.6f}  a1 = {a_lstsq[1]:.6f}  a2 = {a_lstsq[2]:.6f}")
print(f"  maior diferenca Gauss x lstsq: {np.max(np.abs(a - a_lstsq)):.2e}")

s_hat = lambda s: a0 + a1 * np.cos(OMEGA * s) + a2 * np.sin(OMEGA * s)
ds_hat = lambda s: OMEGA * (-a1 * np.sin(OMEGA * s) + a2 * np.cos(OMEGA * s))
res = ya - s_hat(ta)
S = np.sum(res**2)
print(f"  S = {S:.4f}   (desvio padrao dos residuos = {math.sqrt(S / (len(ta) - 3)):.3f})")
print(f"  maior residuo: {res[np.argmax(np.abs(res))]:+.3f} na semana {int(ta[np.argmax(np.abs(res))])}")

A = math.hypot(a1, a2)
t_pico = (math.atan2(a2, a1) / OMEGA) % 52
print(f"  A = {A:.6f}   atan2(a2, a1) = {math.atan2(a2, a1):.6f} rad   t_pico = {t_pico:.4f}")
print(f"  maximo a0 + A = {a0 + A:.4f}, minimo a0 - A = {a0 - A:.4f}"
      f" (semana {(t_pico + 26) % 52:.2f})")
# confere a forma a0 + A cos(omega (t - t_pico))
tt = np.linspace(0, 400, 4001)
dif_forma = np.max(np.abs(s_hat(tt) - (a0 + A * np.cos(OMEGA * (tt - t_pico)))))
print(f"  conferencia da forma com amplitude e fase: {dif_forma:.1e}")
dia = 7 * t_pico - 3      # dia do ano no meio da semana t_pico (semana 1 = dias 1 a 7)
print(f"  dia do ano aproximado do pico: {dia:.1f}")
print(f"  picos de s^ nas semanas {t_pico:.2f}, {t_pico + 52:.2f}, {t_pico + 104:.2f}")

# =====================================================================
# Questao 2: supressao e limiar
# =====================================================================
linha()
print("Questao 2")
depois = t >= T0
td, yd = t[depois], y[depois]
print(f"  semanas usadas: {len(td)} (de {int(td.min())} a {int(td.max())});"
      f" menor s^ nelas = {s_hat(td).min():.3f}")
z = np.log(yd / s_hat(td))
Xz = np.column_stack([np.ones_like(td), td - T0])
b = minimos_quadrados(Xz, z)
b_lstsq = np.linalg.lstsq(Xz, z, rcond=None)[0]
b0, b1 = b
lam = -b1
meia_vida = math.log(2) / lam
Sz = np.sum((z - (b0 + b1 * (td - T0)))**2)
print(f"  b0 = {b0:.6f}   b1 = {b1:.6f}   (lstsq: diferenca {np.max(np.abs(b - b_lstsq)):.1e})")
print(f"  lambda = {lam:.6f} por semana   meia-vida = {meia_vida:.4f} semanas")
print(f"  e^b0 = {math.exp(b0):.4f}   soma dos quadrados em z = {Sz:.4f}")
print(f"  reducao por semana: fator e^-lambda = {math.exp(-lam):.4f}"
      f" ({1 - math.exp(-lam):.2%} a menos por semana)")
for tt_ in (70, 71, 72, 73):
    sel = td == tt_
    if sel.any():
        print(f"    semana {tt_}: IMO = {yd[sel][0]:.1f}  s^ = {s_hat(tt_):.2f}"
              f"  z = {z[sel][0]:+.4f}")
print(f"  media de z nas semanas 70 a 75: {z[(td >= 70) & (td <= 75)].mean():+.4f}")


def y_hat(s, b0=b0, b1=b1):
    return s_hat(s) * np.exp(b0 + b1 * (s - T0))


def g(s, Lim=L):
    return y_hat(s) - Lim


def dg(s):
    """g'(t) = e^(b0 + b1 (t - t0)) [s^'(t) + b1 s^(t)]."""
    return np.exp(b0 + b1 * (s - T0)) * (ds_hat(s) + b1 * s_hat(s))


def raizes(Lim=L):
    """Fase 1: tabela g nas semanas inteiras de T0 a T_MAX.
    Fase 2: refina cada troca de sinal por Newton, partindo do meio."""
    semanas = np.arange(T0, T_MAX + 1)
    gv = g(semanas, Lim)
    lista = []                      # (raiz, iteracoes, semana k, g(k), g(k+1))
    for i in range(len(semanas) - 1):
        if gv[i] == 0:                                   # raiz exata na tabela
            lista.append((semanas[i], 0, semanas[i], gv[i], gv[i + 1]))
        elif gv[i] * gv[i + 1] < 0:                      # troca de sinal
            x0 = semanas[i] + 0.5
            r, it, _ = newton(lambda s: g(s, Lim), dg, x0, tol=1e-10)
            assert semanas[i] <= r <= semanas[i + 1]     # ficou no intervalo
            lista.append((r, it, semanas[i], gv[i], gv[i + 1]))
    return lista


print(f"  y^(t0) = {y_hat(T0):.4f},  g(t0) = {g(T0):.4f}, g'(t0) = {dg(T0):.4f}")
# confere g' com diferenca centrada
sc = np.arange(T0, T_MAX + 1, 7.0)
dif_central = (g(sc + 1e-5) - g(sc - 1e-5)) / 2e-5
print(f"  conferencia de g' por diferenca centrada: maior diferenca relativa = "
      f"{np.max(np.abs(dif_central - dg(sc)) / np.abs(dg(sc))):.1e}")
print("  trocas de sinal de g em semanas inteiras e refinamento por Newton:")
rz = raizes(L)
for r, it, k0, g0, g1 in rz:
    tipo = "desce (fica abaixo de L)" if g0 > 0 else "sobe (volta acima de L)"
    print(f"    [{k0}, {k0 + 1}]  g = {g0:+.4f} / {g1:+.4f}  x0 = {k0 + 0.5}"
          f"  raiz = {r:.10f}  iteracoes = {it}  |g(raiz)| = {abs(g(r)):.1e}  {tipo}")
r_lista = [r for r, *_ in rz]
primeira = r_lista[0]
para_sempre = r_lista[-1]
print(f"  numero de raizes: {len(rz)}")
print(f"  primeira vez abaixo de L: t = {primeira:.4f}")
print(f"  abaixo para sempre a partir de t = {para_sempre:.4f}")
print(f"  depois da ultima raiz: max de g em [{para_sempre:.0f}, {T_MAX}] = "
      f"{g(np.linspace(para_sempre + 1e-6, T_MAX, 200001)).max():.4f}")
for r in r_lista:
    print(f"    t = {r:.2f}: semana do ano = {(r - 1) % 52 + 1:.2f}, s^ = {s_hat(r):.3f},"
          f" e^(b0+b1(t-t0)) = {math.exp(b0 + b1 * (r - T0)):.5f}")
# maximos locais de y^ (picos sazonais) depois de t0
semanas_finas = np.linspace(T0, T_MAX, 330001)
yy = y_hat(semanas_finas)
picos = [i for i in range(1, len(yy) - 1) if yy[i] > yy[i - 1] and yy[i] >= yy[i + 1]]
vales = [i for i in range(1, len(yy) - 1) if yy[i] < yy[i - 1] and yy[i] <= yy[i + 1]]
print("  maximos locais de y^:", ", ".join(f"t = {semanas_finas[i]:.2f} (y^ = {yy[i]:.3f})"
                                        for i in picos))
print("  minimos locais de y^:", ", ".join(f"t = {semanas_finas[i]:.2f} (y^ = {yy[i]:.3f})"
                                        for i in vales))

# (e) envoltoria
t_env = T0 + (b0 + math.log((a0 + A) / L)) / lam
print(f"  t_env = t0 + (b0 + ln((a0 + A)/L))/lambda = {t_env:.4f}")
print(f"  ultima raiz {para_sempre:.4f} < t_env {t_env:.4f}: {para_sempre < t_env}")
print(f"  folga t_env - ultima raiz = {t_env - para_sempre:.2f} semanas")

# (f) Newton partindo de t0, sem tabela
print("  Newton a partir de x0 = t0 = 70, sem tabela:")
_, it_f, hist_f = newton(g, dg, T0, tol=1e-10, max_iter=60)
for i, xk in enumerate(hist_f[:9]):
    print(f"    k = {i}: x = {xk:14.6f}  g(x) = {g(xk):+.6e}  g'(x) = {dg(xk):+.6e}")
print(f"    ... parou em {it_f} iteracoes, x = {hist_f[-1]:.6f}, g = {g(hist_f[-1]):.2e}")
for alvo in r_lista:
    if abs(hist_f[-1] - alvo) < 1e-6:
        print(f"    convergiu para a raiz {alvo:.4f}")
print(f"    minimo local de y^ perto de x4: t = 85.91, y^ = {y_hat(85.91):.3f} (> L,"
      f" g nao troca de sinal ali)")
print(f"    passo de x4 para x5: {hist_f[5] - hist_f[4]:.2f} semanas")
print("    distancia ate a raiz nas ultimas iteracoes: "
      + ", ".join(f"|x{i} - r| = {abs(hist_f[i] - primeira):.2e}" for i in range(5, 9)))
print("  Newton com outros chutes perto de t0 (so para comparar):")
for x0 in (66, 68, 69, 70, 71, 72, 74, 76, 78, 80):
    xr, itr, hr = newton(g, dg, x0, tol=1e-10, max_iter=60)
    ok = abs(g(xr)) < 1e-8
    destino = f"{xr:.4f}" if ok else f"nao convergiu (x = {xr:.4g})"
    print(f"    x0 = {x0}: {destino} em {itr} iteracoes; maior |passo| = "
          f"{max(abs(np.diff(hr))):.1f}")

# =====================================================================
# Questao 3: avanco do gene
# =====================================================================
linha()
print("Questao 3")
p_ingenuo = k / n
p_hat = (k + 0.5) / (n + 1)
logit = np.log(p_hat / (1 - p_hat))
print(f"  {'sem':>4s} {'n':>4s} {'k':>4s} {'k/n':>7s} {'p^':>8s} {'logit':>8s}")
for i in range(len(tg)):
    print(f"  {int(tg[i]):4d} {int(n[i]):4d} {int(k[i]):4d} {p_ingenuo[i]:7.4f}"
          f" {p_hat[i]:8.5f} {logit[i]:8.4f}")
print(f"  amostras com k = n: {int(np.sum(k == n))}; com k = 0: {int(np.sum(k == 0))}")
Xg = np.column_stack([np.ones_like(tg), tg])
c = minimos_quadrados(Xg, logit)
c_lstsq = np.linalg.lstsq(Xg, logit, rcond=None)[0]
c0, c1 = c
r_gene = c1
t50 = -c0 / c1
t95 = t50 + math.log(19) / r_gene
res_logit = logit - (c0 + c1 * tg)
print(f"  c0 = {c0:.6f}  c1 = {c1:.6f}  (lstsq: diferenca {np.max(np.abs(c - c_lstsq)):.1e})")
print(f"  r = {r_gene:.6f} por semana   t50 = {t50:.4f}   t95 = {t95:.4f}")
print(f"  t95 - t50 = ln(19)/r = {math.log(19) / r_gene:.4f}"
      f"   (de 5% a 95%: 2 ln(19)/r = {2 * math.log(19) / r_gene:.2f} semanas)")
print(f"  soma dos quadrados dos residuos no logit = {np.sum(res_logit**2):.4f}")
print("  residuos no logit:", np.array2string(res_logit, precision=3))
p_log = lambda s: 1 / (1 + np.exp(-r_gene * (s - t50)))
print(f"  logistica nas semanas: 74 -> {p_log(74):.4f}, 102 -> {p_log(102):.4f},"
      f" 130 -> {p_log(130):.4f}, 154 -> {p_log(154):.4f}")
print(f"  comparacao: t95 = {t95:.2f} x ultima raiz da Q2 = {para_sempre:.2f}"
      f" (diferenca {para_sempre - t95:.2f} semanas)")
# ajuste so com as amostras com 0 < k < n, para ver o peso das amostras saturadas
meio = (k > 0) & (k < n)
c_m = minimos_quadrados(Xg[meio], logit[meio])
print(f"  sem as amostras com k = n: r = {c_m[1]:.6f}, t50 = {-c_m[0] / c_m[1]:.4f},"
      f" t95 = {-c_m[0] / c_m[1] + math.log(19) / c_m[1]:.4f}")

# =====================================================================
# Questao 4: discussao
# =====================================================================
linha()
print("Questao 4")
sensib = {}
for Lim in (4.0, 5.0, 6.0):
    rr = raizes(Lim)
    sensib[Lim] = rr
    t_env_L = T0 + (b0 + math.log((a0 + A) / Lim)) / lam
    print(f"  L = {Lim:.0f}: {len(rr)} raizes: " + ", ".join(f"{r:.4f}" for r, *_ in rr)
          + f"  | primeira = {rr[0][0]:.2f}  para sempre = {rr[-1][0]:.2f}  t_env = {t_env_L:.2f}")
print(f"  ln(6/5)/lambda = {math.log(6 / 5) / lam:.2f} semanas;"
      f" ln(5/4)/lambda = {math.log(5 / 4) / lam:.2f} semanas")
print(f"  t95 = {t95:.2f}  x  para sempre (L = 5) = {para_sempre:.2f}")
print(f"  y^ na semana t95: {y_hat(t95):.3f}")
print(f"  ultima semana com dados: {int(t.max())}")
# observado: semanas em que o IMO medido ficou abaixo de 5
abaixo = td[yd < L]
print(f"  semanas com IMO medido < 5: {int(abaixo.min())} a {int(abaixo.max())}"
      f" ({len(abaixo)} semanas)")
# quanto lambda teria de mudar para o pico de ~212 chegar a L
pico2 = semanas_finas[picos[2]]
lam_crit = (b0 + math.log(s_hat(pico2) / L)) / (pico2 - T0)
print(f"  pico de y^ em t = {pico2:.2f} vale {y_hat(pico2):.3f}; ele chega a L = 5 se"
      f" lambda = {lam_crit:.5f} ({(lam - lam_crit) / lam:.1%} menor)")
# lambda ajustado em cada metade dos dados depois da soltura
for nome, sel in (("70-113", td <= 113), ("114-156", td >= 114)):
    bb = minimos_quadrados(Xz[sel], z[sel])
    print(f"  lambda so com as semanas {nome}: {-bb[1]:.5f}  (b0 = {bb[0]:+.4f})")
dz = z - (b0 + b1 * (td - T0))
print(f"  desvio padrao dos residuos em z: {math.sqrt(np.sum(dz**2) / (len(td) - 2)):.4f}")

# =====================================================================
# Bonus: Euler na logistica
# =====================================================================
linha()
print("Bonus: Euler em p' = r p (1 - p), de t0 ate t0 + 28")
f_log = lambda s, p: r_gene * p * (1 - p)
p_ini = p_log(T0)
p_fim = p_log(T0 + 28)
print(f"  p(t0) = {p_ini:.6f}   exato p(t0 + 28) = {p_fim:.6f}")
erros_b = []
for h in (4, 2, 1):
    p = p_ini
    s = float(T0)
    for _ in range(round(28 / h)):
        p = p + h * f_log(s, p)
        s += h
    e = p - p_fim
    erros_b.append(e)
    print(f"  h = {h}: {round(28 / h):2d} passos  p = {p:.6f}  erro = {e:+.6f}")
print(f"  razoes: e(4)/e(2) = {erros_b[0] / erros_b[1]:.3f},"
      f"  e(2)/e(1) = {erros_b[1] / erros_b[2]:.3f}")
print(f"  ordem observada: log2 das razoes = {math.log2(erros_b[0] / erros_b[1]):.3f},"
      f" {math.log2(erros_b[1] / erros_b[2]):.3f}")

# =====================================================================
# Quadro-resumo
# =====================================================================
linha()
print("Quadro-resumo (4 algarismos significativos; semanas com 2 casas)")
sig = lambda v: f"{v:.4g}"
print(f"  Q1: a0 = {sig(a0)}, a1 = {sig(a1)}, a2 = {sig(a2)}, S = {sig(S)} | A = {sig(A)},"
      f" t_pico = {t_pico:.2f}")
print(f"  Q2: b0 = {sig(b0)}, lambda = {sig(lam)}, meia-vida = {sig(meia_vida)} | raizes = "
      + ", ".join(f"{r:.2f}" for r in r_lista)
      + f"; primeira = {primeira:.2f}; para sempre = {para_sempre:.2f}; t_env = {t_env:.2f}")
print(f"  Q3: r = {sig(r_gene)}, t50 = {t50:.2f} | t95 = {t95:.2f}")
print(f"  Q4: para sempre L = 4: {sensib[4.0][-1][0]:.2f}; L = 6: {sensib[6.0][-1][0]:.2f}")
print("  Bonus: erros " + ", ".join(f"h = {h}: {sig(e)}" for h, e in zip((4, 2, 1), erros_b)))

# =====================================================================
# Figuras
# =====================================================================
COR_ANTES, COR_DEPOIS = "#1f3a5f", "#d9622b"

# Q1: dados e s^(t)
fig, ax = plt.subplots(figsize=(8.5, 3.8))
tt = np.linspace(1, 156, 2000)
ax.plot(ta, ya, "o", ms=3.5, color=COR_ANTES, label="IMO antes da soltura (ajuste)")
ax.plot(td, yd, "o", ms=3.5, color=COR_DEPOIS, label="IMO depois da soltura")
ax.plot(tt, s_hat(tt), "-", color="0.25", lw=1.4, label=r"$\hat s(t)$ ajustada")
ax.axvline(T0, ls="--", color="gray", lw=1)
ax.axhline(L, ls=":", color="gray", lw=1)
ax.text(T0 + 1, 103, r"$t_0 = 70$", color="gray", fontsize=9)
ax.text(2, L + 1.5, "L = 5", color="gray", fontsize=8)
for pk in (t_pico, t_pico + 52, t_pico + 104):
    ax.plot(pk, a0 + A, "v", color="0.25", ms=6)
ax.set_xlabel("semana")
ax.set_ylabel("IMO (ovos/armadilha)")
ax.set_xlim(0, 157)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(PASTA_FIG / "parte3_q1_sazonal.png", dpi=200)
plt.close(fig)

# Q2: y^ e g(t) com as raizes
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True,
                               gridspec_kw={"height_ratios": [1.1, 1]})
tt = np.linspace(T0, T_MAX, 4000)
ax1.semilogy(td, yd, "o", ms=3, color=COR_DEPOIS, label="IMO observado")
ax1.semilogy(tt, y_hat(tt), "-", color="0.2", lw=1.3,
             label=r"$\hat y(t) = \hat s(t)\,e^{b_0 + b_1 (t - t_0)}$")
ax1.semilogy(tt, (a0 + A) * np.exp(b0 + b1 * (tt - T0)), "--", color="C2", lw=1.1,
             label=r"envoltória $(a_0 + A)\,e^{b_0 + b_1 (t - t_0)}$")
ax1.axhline(L, ls=":", color="gray")
ax1.text(372, L * 1.15, "L = 5", color="gray", fontsize=8)
ax1.axvline(156, ls="-.", color="0.6", lw=0.9)
ax1.text(157, 60, "fim dos\ndados", fontsize=8, color="0.45")
ax1.set_ylabel("IMO (ovos/armadilha)")
ax1.set_ylim(0.05, 200)
ax1.legend(fontsize=8, loc="upper right")
ax2.plot(tt, g(tt), "-", color="0.2", lw=1.3, label=r"$g(t) = \hat y(t) - L$")
ax2.axhline(0, color="black", lw=0.8)
ax2.plot(r_lista, [0] * len(r_lista), "o", color="C3", ms=7, label="raízes (Newton)")
for r, (dx, dy, ha) in zip(r_lista, [(-6, 10, "right"), (6, -16, "left"), (6, 10, "left")]):
    ax2.annotate(br(r), (r, 0), xytext=(dx, dy), textcoords="offset points", ha=ha,
                 fontsize=8, color="C3",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
ax2.axvline(t_env, ls="--", color="C2", lw=1.1)
ax2.text(t_env + 2, 6, r"$t_{env}$" + f" = {br(t_env)}", color="C2", fontsize=9)
ax2.axvline(156, ls="-.", color="0.6", lw=0.9)
ax2.set_ylim(-6, 10)
ax2.set_xlim(T0, T_MAX)
ax2.set_xlabel("semana")
ax2.set_ylabel("g(t) (ovos/armadilha)")
ax2.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(PASTA_FIG / "parte3_q2_raizes.png", dpi=200)
plt.close(fig)

# Q3: amostras e logistica
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
tt = np.linspace(60, 170, 1000)
ax1.plot(tg, p_hat, "s", color="C2", ms=5, label=r"amostras, $\hat p = (k + 0{,}5)/(n + 1)$")
ax1.plot(tt, p_log(tt), "-", color="0.2", lw=1.3, label="logística ajustada")
ax1.axhline(0.95, ls=":", color="gray")
ax1.axvline(t50, ls="--", color="0.5", lw=0.9)
ax1.axvline(t95, ls="--", color="C3", lw=0.9)
ax1.text(t50 + 1, 0.05, r"$t_{50}$" + f" = {br(t50)}", fontsize=8)
ax1.text(t95 + 1, 0.30, r"$t_{95}$" + f" = {br(t95)}", fontsize=8, color="C3")
ax1.set_xlabel("semana")
ax1.set_ylabel("fração de ovos com o gene")
ax1.yaxis.set_major_formatter(VIRGULA)
ax1.set_xlim(60, 170)
ax1.legend(fontsize=8, loc="center right")
ax2.plot(tg, logit, "s", color="C2", ms=5, label=r"$\ln(\hat p/(1 - \hat p))$")
ax2.plot(tt, c0 + c1 * tt, "-", color="0.2", lw=1.3, label=r"reta $c_0 + c_1 t$")
ax2.axhline(0, color="black", lw=0.6)
ax2.set_xlabel("semana")
ax2.set_ylabel("logit")
ax2.set_xlim(60, 170)
ax2.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(PASTA_FIG / "parte3_q3_gene.png", dpi=200)
plt.close(fig)
print("figuras salvas em", PASTA_FIG)
