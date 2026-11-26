"""Funções do TC4 de Cálculo Numérico.

Parte 1: regras do trapézio e de Simpson (aula de integração de 27/10).
Parte 2: Euler, ponto médio e RK4 (aula de EDOs de 06/11, slide 14).
Parte 3: eliminação de Gauss com pivoteamento parcial (a função resolve do
TC3, escrita pelo grupo no laboratório de 13/10) e método de Newton (TC1).
"""
import numpy as np


# ------------------------------------------------------------ integração

def trapezio(y, h):
    """Regra do trapézio composta para valores y_0, ..., y_n igualmente
    espaçados de h:  h/2 [y_0 + 2(y_1 + ... + y_(n-1)) + y_n]."""
    y = np.asarray(y, float)
    return h / 2 * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])


def simpson(y, h):
    """Regra de Simpson (1/3) composta. Precisa de n par (número ímpar de
    pontos). Pesos 1, 4, 2, 4, ..., 2, 4, 1, tudo vezes h/3."""
    y = np.asarray(y, float)
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 precisa de um número par de subintervalos")
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


def simpson_38(y, h):
    """Regra 3/8 de Simpson em 3 subintervalos (4 pontos):
    3h/8 (y_0 + 3 y_1 + 3 y_2 + y_3)."""
    y0, y1, y2, y3 = y
    return 3 * h / 8 * (y0 + 3 * y1 + 3 * y2 + y3)


def nos(a, b, n):
    """Os n+1 pontos igualmente espaçados de [a, b] e o passo h."""
    return np.linspace(a, b, n + 1), (b - a) / n


# ------------------------------------------------------------------ EDOs
# As três funções seguem o slide 14 da aula de EDOs. Para andar para trás
# no tempo, como no escape room, basta chamar com h negativo.

def euler(f, t0, y0, h, n):
    t, y = t0, y0
    for _ in range(n):
        y = y + h * f(t, y)
        t = t + h
    return y


def ponto_medio(f, t0, y0, h, n):
    """RK2 com c = 1/2, b1 = 0, b2 = 1 (slide 8)."""
    t, y = t0, y0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        y = y + h * k2
        t = t + h
    return y


def rk4(f, t0, y0, h, n):
    t, y = t0, y0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
    return y


# ------------------------------------------------------- sistemas lineares

def gauss_pivoteamento(A, b):
    """Resolve A x = b por eliminação de Gauss com pivoteamento parcial,
    seguida de retrossubstituição (slides 14 e 18 de sistemas lineares).
    É a função resolve do TC3, só com outro nome."""
    A = np.array(A, dtype=float)    # cópias, para não alterar A e b de fora
    b = np.array(b, dtype=float)
    n = len(b)

    # eliminação: zera os elementos abaixo da diagonal, coluna por coluna
    for k in range(n - 1):
        # pivoteamento parcial: traz para a linha k o maior |A[i, k]|, i >= k
        p = k + np.argmax(np.abs(A[k:, k]))
        if A[p, k] == 0:
            raise ValueError("matriz singular")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]        # multiplicador, |m| <= 1
            A[i, k:] = A[i, k:] - m * A[k, k:]
            b[i] = b[i] - m * b[k]
    if A[n - 1, n - 1] == 0:
        raise ValueError("matriz singular")

    # retrossubstituição
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def minimos_quadrados(X, y):
    """Monta as equações normais X^T X a = X^T y e resolve com Gauss."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    return gauss_pivoteamento(X.T @ X, X.T @ y)


# ------------------------------------------------------- zeros de funções

def newton(g, dg, x0, tol=1e-10, max_iter=100):
    """Newton-Raphson (slide 9 de zeros de funções):
    x_(k+1) = x_k - g(x_k) / g'(x_k), parando quando |x_(k+1) - x_k| < tol.

    Devolve (x, número de iterações, lista com x_0, x_1, ...)."""
    x = float(x0)
    historico = [x]
    for k in range(1, max_iter + 1):
        d = dg(x)
        if d == 0:
            raise ZeroDivisionError(f"g'(x) = 0 em x = {x}")
        x_novo = x - g(x) / d
        historico.append(x_novo)
        if abs(x_novo - x) < tol:
            return x_novo, k, historico
        x = x_novo
    return x, max_iter, historico
