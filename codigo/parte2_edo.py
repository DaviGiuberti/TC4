"""TC4 parte 2: Euler e RK4 no Caso da Biblioteca (30/10) e no Recurso (03/11)."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from metodos import euler, ponto_medio, rk4

VIRGULA = FuncFormatter(lambda v, pos: f"{v:g}".replace(".", ","))

PASTA_FIG = Path(__file__).resolve().parent.parent / "figuras"
PASTA_FIG.mkdir(exist_ok=True)

VERSAO = "A"          # versão do Recurso usada no relatório

# laudo do primeiro julgamento e registrador dos livros raros (Ta a cada 0,5 h)
DADOS = {
    "A": dict(k=0.196, Ti=18.0, L=4.0, TL=27.4,
              Ta=[18.0, 19.8, 21.2, 22.1, 22.8, 23.3, 23.6, 23.9, 24.0]),
    "B": dict(k=0.178, Ti=19.0, L=4.0, TL=29.4,
              Ta=[19.0, 20.7, 21.9, 22.8, 23.4, 23.9, 24.2, 24.4, 24.6]),
    "C": dict(k=0.219, Ti=18.0, L=3.5, TL=25.7,
              Ta=[18.0, 19.6, 20.7, 21.5, 22.1, 22.5, 22.8, 23.0]),
}

# janelas sem álibi (em horas do relógio, 1h00 = 25)
SEM_ALIBI = {
    "Fantasma": (20 + 40 / 60, 21 + 15 / 60),
    "Vampiro": (21 + 35 / 60, 22 + 10 / 60),
    "Múmia": (22 + 25 / 60, 23.0),
    "Lobisomem": (23 + 20 / 60, 25.0),
}


def hora_da_morte(T0, k, Ti):
    """tm = -(1/k) ln((37 - Ti)/(T(0) - Ti)); hora do relógio = 24 + tm."""
    return 24 - math.log((37 - Ti) / (T0 - Ti)) / k


def relogio(hora):
    hh, mm = divmod(round(hora * 60), 60)
    return f"{hh:02d}h{mm:02d}"


def culpado(hora):
    nomes = [s for s, (a, b) in SEM_ALIBI.items() if a <= hora <= b]
    return ", ".join(nomes) if nomes else "ninguém sem álibi"


def f_recurso(d):
    """T' = -k (T - Ta(t)), com Ta lido da tabela (só existe de 0,5 em 0,5 h)."""
    def f(t, T):
        i = t / 0.5
        if abs(i - round(i)) > 1e-9:
            raise ValueError(f"Ta não foi medida em t = {t}")
        return -d["k"] * (T - d["Ta"][round(i)])
    return f


def linha():
    print("=" * 70)


# ------------------------------------------------------------ Questão 1
linha()
print(f"Questão 1: Recurso, versão {VERSAO}, Euler h = 0,5 x RK4 h = 1")
d = DADOS[VERSAO]
f = f_recurso(d)
nE = round(d["L"] / 0.5)
nR = round(d["L"] / 1.0)

# passos de Euler, para trás
T = d["TL"]
t = d["L"]
print(f"  Euler, h = 0,5 ({nE} passos, {nE} avaliações de f)")
for _ in range(nE):
    incl = f(t, T)
    print(f"    sai de t = {t:.1f}  Ta = {d['Ta'][round(t / 0.5)]:.1f}  T = {T:.3f}"
          f"  f = {incl:+.3f}  ->  T({t - 0.5:.1f}) = {T - 0.5 * incl:.3f}")
    T, t = T - 0.5 * incl, t - 0.5
T0_euler = T

# passos do RK4, para trás (h = -1), mostrando k1..k4
T = d["TL"]
t = d["L"]
h = -1.0
print(f"  RK4, h = 1 ({nR} passos, {4 * nR} avaliações de f)")
for _ in range(nR):
    k1 = f(t, T)
    k2 = f(t + h / 2, T + h / 2 * k1)
    k3 = f(t + h / 2, T + h / 2 * k2)
    k4 = f(t + h, T + h * k3)
    T_novo = T + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    print(f"    de t = {t:.0f} para {t + h:.0f}: k1 = {k1:+.4f} k2 = {k2:+.4f}"
          f" k3 = {k3:+.4f} k4 = {k4:+.4f}  T = {T_novo:.4f}")
    T, t = T_novo, t + h
T0_rk4 = T
assert abs(T0_rk4 - rk4(f, d["L"], d["TL"], -1.0, nR)) < 1e-12

for nome, T0 in (("Euler h = 0,5", T0_euler), ("RK4 h = 1", T0_rk4)):
    hm = hora_da_morte(T0, d["k"], d["Ti"])
    print(f"  {nome:14s} T(0) = {T0:.3f}  tm = {hm - 24:+.4f} h  morte às {relogio(hm)}"
          f"  -> sem álibi: {culpado(hm)}")
hE = hora_da_morte(T0_euler, d["k"], d["Ti"])
hR = hora_da_morte(T0_rk4, d["k"], d["Ti"])
print(f"  diferença: {(hR - hE) * 60:.1f} min")

print("  As três versões (conferência):")
for v, dv in DADOS.items():
    fv = f_recurso(dv)
    tE = euler(fv, dv["L"], dv["TL"], -0.5, round(dv["L"] / 0.5))
    # na versão C, L = 3,5: o RK4 com h = 1 precisaria de Ta em t = -0,5 no
    # último passo; fazemos 3 passos de h = 1 e um último de h = 0,5 (que pede
    # Ta em 0,25 h e não existe) -> marcamos como indisponível
    if abs(dv["L"] - round(dv["L"])) < 1e-9:
        tR = rk4(fv, dv["L"], dv["TL"], -1.0, round(dv["L"]))
        sR = f"{tR:.3f} -> {relogio(hora_da_morte(tR, dv['k'], dv['Ti']))}" \
             f" ({culpado(hora_da_morte(tR, dv['k'], dv['Ti']))})"
    else:
        sR = "RK4 com h = 1 não cabe em L = 3,5 h com a tabela de 30 min"
    print(f"    versão {v}: Euler {tE:.3f} -> {relogio(hora_da_morte(tE, dv['k'], dv['Ti']))}"
          f" ({culpado(hora_da_morte(tE, dv['k'], dv['Ti']))});  RK4 {sR}")

# ------------------------------------------------------------ Questão 2
linha()
print("Questão 2: caso de 30/10 (rampa Ta = Ti + 3t), versão A, solução exata")
k, Ti, L, TL, b = 0.196, 18.0, 4.0, 27.4, 3.0
f_rampa = lambda t, T: -k * (T - Ti - b * t)
C = (TL - Ti - b * L + b / k) * math.exp(k * L)
T0_exato = Ti - b / k + C
h_exata = hora_da_morte(T0_exato, k, Ti)
print(f"  T(t) = Ti + b t - b/k + C e^(-kt), C = {C:.5f}")
print(f"  exato: T(0) = {T0_exato:.5f}  morte às {relogio(h_exata)}  (tm = {h_exata - 24:.5f} h)")

passos = [1.0, 0.5, 0.25, 0.125]
erros = {"euler": [], "ponto_medio": [], "rk4": []}
print(f"  {'h':>6s} {'passos':>6s} {'T(0) Euler':>11s} {'erro':>8s} {'razão':>6s}"
      f" {'hora':>6s} {'erro (min)':>10s}")
anterior = None
for hh in passos:
    n = round(L / hh)
    T0 = euler(f_rampa, L, TL, -hh, n)
    e = T0_exato - T0
    erros["euler"].append(abs(e))
    erros["ponto_medio"].append(abs(T0_exato - ponto_medio(f_rampa, L, TL, -hh, n)))
    erros["rk4"].append(abs(T0_exato - rk4(f_rampa, L, TL, -hh, n)))
    hm = hora_da_morte(T0, k, Ti)
    razao = f"{anterior / e:6.3f}" if anterior else "     -"
    print(f"  {hh:6.3f} {n:6d} {T0:11.3f} {e:8.4f} {razao} {relogio(hm):>6s}"
          f" {(hm - h_exata) * 60:10.2f}")
    anterior = e
print("  ponto médio (ordem 2), erros e razões:")
for i, hh in enumerate(passos):
    r = erros["ponto_medio"][i - 1] / erros["ponto_medio"][i] if i else float("nan")
    print(f"    h = {hh:5.3f}  erro = {erros['ponto_medio'][i]:.3e}  razão = {r:.3f}")
print("  RK4, erros e razões:")
for i, hh in enumerate(passos):
    r = erros["rk4"][i - 1] / erros["rk4"][i] if i else float("nan")
    print(f"    h = {hh:5.3f}  erro = {erros['rk4'][i]:.3e}  razão = {r:.3f}")

# ------------------------------------------------------------ Questão 3
linha()
print("Questão 3: passos de Euler para errar a hora da morte em menos de 1 min")
n = 4
while True:
    T0 = euler(f_rampa, L, TL, -L / n, n)
    erro_min = abs(hora_da_morte(T0, k, Ti) - h_exata) * 60
    if erro_min < 1:
        break
    n += 1
print(f"  menor número de passos: n = {n} (h = {L / n:.5f} h = {L / n * 60:.2f} min),"
      f" erro = {erro_min:.3f} min")
for m in (n - 1, n):
    T0 = euler(f_rampa, L, TL, -L / m, m)
    print(f"    n = {m}: T(0) = {T0:.4f}  erro na hora = "
          f"{abs(hora_da_morte(T0, k, Ti) - h_exata) * 60:.4f} min")
# estimativa pela ordem 1: erro em minutos ~ c h, com c tirado de h = 0,125
T0 = euler(f_rampa, L, TL, -0.125, 32)
c = abs(hora_da_morte(T0, k, Ti) - h_exata) * 60 / 0.125
print(f"  estimativa por erro = c h: c = {c:.2f} min/h -> h < {1 / c:.4f} h,"
      f" n > {L * c:.0f} passos")
T0 = rk4(f_rampa, L, TL, -1.0, 4)
print(f"  RK4 h = 1: 4 passos, 16 avaliações de f, erro em T(0) = {abs(T0 - T0_exato):.2e},"
      f" erro na hora = {abs(hora_da_morte(T0, k, Ti) - h_exata) * 3600:.2f} s")
print(f"  custo: Euler {n} avaliações x RK4 16 avaliações -> {n / 16:.1f} vezes")

# ------------------------------------------------------------ Questão 4
linha()
print("Questão 4: ponto médio, c = 1/2, b1 = 0, b2 = 1")
c, b1, b2 = 0.5, 0.0, 1.0
print(f"  b1 + b2 = {b1 + b2}   b2 c = {b2 * c}")

# ------------------------------------------------------------ figura
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
tt = np.arange(0, d["L"] + 0.01, 0.5)
TE = [euler(f, d["L"], d["TL"], -0.5, round((d["L"] - s) / 0.5)) for s in tt]
tr = np.arange(0, d["L"] + 0.01, 1.0)
TR = [rk4(f, d["L"], d["TL"], -1.0, round(d["L"] - s)) for s in tr]
ax1.plot(tt, d["Ta"], "s-", color="0.6", ms=4, label="sala, $T_a$ (registrador)")
ax1.plot(tt, TE, "o-", color="C3", ms=5, label="corpo, Euler $h = 0{,}5$")
ax1.plot(tr, TR, "D--", color="C0", ms=6, label="corpo, RK4 $h = 1$")
ax1.set_xlabel("t (h, a partir da meia-noite)")
ax1.set_ylabel("temperatura (°C)")
ax1.set_title(f"Recurso, versão {VERSAO}: do fim do apagão até 0h00", fontsize=10)
ax1.xaxis.set_major_formatter(VIRGULA)
ax1.legend(fontsize=8)
hs = np.array(passos)
ax2.loglog(hs, erros["euler"], "o-", color="C3", label="Euler (inclinação 1)")
ax2.loglog(hs, erros["ponto_medio"], "s-", color="C2", label="ponto médio (inclinação 2)")
ax2.loglog(hs, erros["rk4"], "D-", color="C0", label="RK4 (inclinação 4)")
ax2.set_xticks(hs)
ax2.xaxis.set_major_formatter(VIRGULA)
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel("passo h (h)")
ax2.set_ylabel("|erro em T(0)| (°C)")
ax2.set_title("Caso de 30/10: erro contra a solução exata", fontsize=10)
ax2.legend(fontsize=8)
ax2.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(PASTA_FIG / "parte2_edo.png", dpi=200)
plt.close(fig)
