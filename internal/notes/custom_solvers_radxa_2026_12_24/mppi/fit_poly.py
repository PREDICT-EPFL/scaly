"""Fit sin(d)/d and tan(d/2)/d as polynomials in d^2 over |d| <= 0.4 rad, the largest angle step (dt * omega_max)."""
import numpy as np
from numpy.polynomial import chebyshev as C, polynomial as P
x = np.cos(np.pi * (np.arange(400) + 0.5) / 400); t = 0.08 * (x + 1); d = np.sqrt(t)
tt = np.linspace(1e-12, 0.16, 20001); dd = np.sqrt(tt)
for name, g in (("sin", lambda d: np.sin(d) / d), ("tan", lambda d: np.tan(d / 2) / d)):
  for n in range(1, 8):
    p = C.Chebyshev(C.chebfit(x, g(d) - g(1e-9), n), domain=[0, 0.16]).convert(kind=P.Polynomial).coef
    p[0] += g(1e-9)
    print(name, n, ", ".join(f"{c:.17g}" for c in p), " max rel err %.1e" % np.abs(P.polyval(tt, p) / g(dd) - 1).max())
