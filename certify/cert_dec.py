"""A small interval class on Python's decimal numbers: the four operations rounded outward by the decimal context, sqrt/exp/ln widened by
two units in the last place around the correctly rounded value.  Used by cert_c0_dec.py only, and independent of iv.py."""
import json, os
from decimal import Decimal as Dc, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN

PREC = 80
LO = Context(prec=PREC, rounding=ROUND_FLOOR, Emax=10 ** 9, Emin=-10 ** 9)
HI = Context(prec=PREC, rounding=ROUND_CEILING, Emax=10 ** 9, Emin=-10 ** 9)
MID = Context(prec=PREC + 6, rounding=ROUND_HALF_EVEN, Emax=10 ** 9, Emin=-10 ** 9)
OUT = os.path.join(os.path.dirname(__file__), '..', 'out')


def _wide(x, up):
    """two units in the last place of an 80-digit number, outward"""
    if x == 0: return Dc(0)
    u = Dc(1).scaleb(x.adjusted() - PREC + 2)
    return (HI.add(x, u) if up else LO.subtract(x, u))


class Iv:
    def __init__(s, a, b=None):
        s.a = Dc(a) if not isinstance(a, Dc) else a
        s.b = s.a if b is None else (Dc(b) if not isinstance(b, Dc) else b)
        assert s.a <= s.b
    @staticmethod
    def of(x): return x if isinstance(x, Iv) else Iv(Dc(str(x)) if not isinstance(x, int) else Dc(x))
    def __add__(s, o): o = Iv.of(o); return Iv(LO.add(s.a, o.a), HI.add(s.b, o.b))
    __radd__ = __add__
    def __neg__(s): return Iv(s.b.copy_negate(), s.a.copy_negate())     # exact (a plain unary minus would round to the default 28-digit context)
    def __sub__(s, o): o = Iv.of(o); return Iv(LO.subtract(s.a, o.b), HI.subtract(s.b, o.a))
    def __rsub__(s, o): return Iv.of(o) - s
    def __mul__(s, o):
        o = Iv.of(o); c = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return Iv(min(LO.multiply(x, y) for x, y in c), max(HI.multiply(x, y) for x, y in c))
    __rmul__ = __mul__
    def __truediv__(s, o):
        o = Iv.of(o); assert o.a > 0 or o.b < 0
        c = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return Iv(min(LO.divide(x, y) for x, y in c), max(HI.divide(x, y) for x, y in c))
    def __rtruediv__(s, o): return Iv.of(o) / s
    def sqrt(s): assert s.a >= 0; return Iv(max(Dc(0), _wide(MID.sqrt(s.a), False)), _wide(MID.sqrt(s.b), True))
    def exp(s): return Iv(_wide(MID.exp(s.a), False), _wide(MID.exp(s.b), True))
    def ln(s): assert s.a > 0; return Iv(_wide(MID.ln(s.a), False), _wide(MID.ln(s.b), True))
    def hull(s, o): return Iv(min(s.a, o.a), max(s.b, o.b))
    @staticmethod
    def vmax(x, y): return Iv(max(x.a, y.a), max(x.b, y.b))
    @staticmethod
    def vmin(x, y): return Iv(min(x.a, y.a), min(x.b, y.b))


def pi_iv():
    """Machin: pi = 16 arctan(1/5) - 4 arctan(1/239), alternating series with the first omitted term as the error"""
    def atan_inv(n):
        x = Iv(1) / n; x2 = x * x; term = x; tot = Iv(0); k = 0
        while term.b > Dc(10) ** (-PREC - 5):
            tot = tot + (term / (2 * k + 1) if k % 2 == 0 else -(term / (2 * k + 1)))
            term = term * x2; k += 1
        err = term / (2 * k + 1)
        return Iv(LO.subtract(tot.a, err.b), HI.add(tot.b, err.b))      # directed rounding (not the default context)
    return 16 * atan_inv(5) - 4 * atan_inv(239)
