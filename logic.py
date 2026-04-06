import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application

def parse_equation(eq_str):
    """Parses a string into a SymPy expression, allowing implicit multiplication (like 2x -> 2*x)."""
    if not eq_str or eq_str.isspace():
        return None, False, "Empty expression"
        
    # Replace common notation issues
    eq_str = eq_str.replace('^', '**')
    
    transformations = standard_transformations + (implicit_multiplication_application,)
    try:
        expr = parse_expr(eq_str, transformations=transformations)
        return expr, True, ""
    except Exception as e:
        return None, False, f"Syntax Error: {str(e)}"

class RootFinder:
    def __init__(self, expr, x_sym=sp.Symbol('x'), max_iter=100, tol=1e-6):
        self.expr = expr
        self.x_sym = x_sym
        self.max_iter = max_iter
        self.tol = tol
        # Convert sympy expression to a numpy-compatible lambda for fast evaluation
        # Replace complex functions dynamically if needed, but lambdify handles most
        self.f = sp.lambdify(self.x_sym, self.expr, 'numpy')
        
    def _evaluate(self, x_val):
        try:
            val = float(self.f(x_val))
            if np.isinf(val) or np.isnan(val):
                return np.nan
            return val
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            return np.nan

    def bisection(self, a, b):
        history = []
        fa = self._evaluate(a)
        fb = self._evaluate(b)
        
        if np.isnan(fa) or np.isnan(fb):
            return {"error": "Function evaluates to NaN/Inf at bounds.", "history": history}
        if fa * fb > 0:
             return {"error": "f(a) and f(b) must have opposite signs (no guaranteed root).", "history": history}
             
        for i in range(self.max_iter):
            c = (a + b) / 2
            fc = self._evaluate(c)
            
            history.append({
                "iter": i+1,
                "a": a, "b": b, "c": c,
                "fa": fa, "fb": fb, "fc": fc,
                "error": abs(b - a) / 2
            })
            
            if abs(b - a) / 2 < self.tol or fc == 0:
                break
                
            if fa * fc < 0:
                b, fb = c, fc
            else:
                a, fa = c, fc
                
        return {"root": c, "history": history, "error": None}

    def regula_falsi(self, a, b):
        history = []
        fa = self._evaluate(a)
        fb = self._evaluate(b)
        
        if np.isnan(fa) or np.isnan(fb):
            return {"error": "Function evaluates to NaN/Inf at bounds.", "history": history}
        if fa * fb > 0:
             return {"error": "f(a) and f(b) must have opposite signs.", "history": history}
             
        c = a
        for i in range(self.max_iter):
            try:
                c_prev = c
                # Formula for False Position
                c = (a * fb - b * fa) / (fb - fa)
            except ZeroDivisionError:
                break
                
            fc = self._evaluate(c)
            
            error = abs(c - c_prev) if i > 0 else abs(b - a)
            
            history.append({
                "iter": i+1,
                "a": a, "b": b, "c": c,
                "fa": fa, "fb": fb, "fc": fc,
                "error": error
            })
            
            if error < self.tol or fc == 0:
                break
                
            if fa * fc < 0:
                b, fb = c, fc
            else:
                a, fa = c, fc
                
        return {"root": c, "history": history, "error": None}

    def newton_raphson(self, x0):
        history = []
        df_expr = sp.diff(self.expr, self.x_sym)
        df = sp.lambdify(self.x_sym, df_expr, 'numpy')
        
        x = x0
        for i in range(self.max_iter):
            fx = self._evaluate(x)
            try:
                dfx = float(df(x))
            except:
                dfx = np.nan
                
            if np.isnan(fx) or np.isnan(dfx):
                return {"error": "Math error or NaN evaluation.", "history": history}
            if dfx == 0:
                return {"error": "Derivative is 0. Method fails.", "history": history}
                
            x_next = x - fx / dfx
            error = abs(x_next - x)
            
            history.append({
                 "iter": i+1,
                 "x": x,
                 "fx": fx,
                 "dfx": dfx,
                 "x_next": x_next,
                 "error": error
            })
            
            if error < self.tol or fx == 0:
                x = x_next
                break
            x = x_next
            
        return {"root": x, "history": history, "error": None}

    def secant(self, x0, x1):
        history = []
        for i in range(self.max_iter):
            f0 = self._evaluate(x0)
            f1 = self._evaluate(x1)
            
            if np.isnan(f0) or np.isnan(f1):
                return {"error": "Math Error.", "history": history}
            if f1 - f0 == 0:
                return {"error": "f(x1) - f(x0) = 0. Division by zero.", "history": history}
                
            x_next = x1 - f1 * (x1 - x0) / (f1 - f0)
            error = abs(x_next - x1)
            
            history.append({
                "iter": i+1,
                "x0": x0, "x1": x1,
                "f0": f0, "f1": f1,
                "x_next": x_next,
                "error": error
            })
            
            if error < self.tol or f1 == 0:
                x1 = x_next
                break
            x0, x1 = x1, x_next
            
        return {"root": x1, "history": history, "error": None}

    def fixed_point(self, x0, g_expr_str):
        # Requires the user to provide their own g(x) such that x = g(x)
        g_expr, success, _ = parse_equation(g_expr_str)
        if not success:
            return {"error": "Invalid g(x) expression.", "history": []}
            
        g = sp.lambdify(self.x_sym, g_expr, 'numpy')
        history = []
        
        x = x0
        for i in range(self.max_iter):
            try:
                x_next = float(g(x))
            except:
                return {"error": "Evaluation error in g(x).", "history": history}
                
            if np.isnan(x_next) or np.isinf(x_next):
                return {"error": "g(x) diverges to infinity/NaN.", "history": history}
                
            error = abs(x_next - x)
            history.append({
                "iter": i+1,
                "x": x,
                "gx": x_next,
                "error": error
            })
            
            if error < self.tol:
                x = x_next
                break
            x = x_next
            
        return {"root": x, "history": history, "error": None}


class Interpolator:
    # Newton's Divided Difference
    @staticmethod
    def divided_difference(x, y):
        n = len(x)
        coef = np.zeros([n, n])
        coef[:,0] = y
        
        for j in range(1, n):
            for i in range(n-j):
                try:
                    coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x[i+j] - x[i])
                except ZeroDivisionError:
                    coef[i][j] = np.nan
        return coef

    # Forward Difference (for equidistant points)
    @staticmethod
    def forward_difference(y):
        n = len(y)
        coef = np.zeros([n, n])
        coef[:,0] = y
        
        for j in range(1, n):
            for i in range(n-j):
                coef[i][j] = coef[i+1][j-1] - coef[i][j-1]
        return coef

    # Backward Difference Mode
    @staticmethod
    def backward_difference(y):
        n = len(y)
        coef = np.zeros([n, n])
        coef[:, 0] = y
        
        for j in range(1, n):
            for i in range(n-1, j-1, -1):
                coef[i][j] = coef[i][j-1] - coef[i-1][j-1]
        return coef

    @staticmethod
    def construct_divided_poly(x_data, coef, x_sym=sp.Symbol('x')):
        n = len(x_data)
        poly = coef[0,0]
        for i in range(1, n):
            term = coef[0,i]
            for j in range(i):
                term *= (x_sym - x_data[j])
            poly += term
        return sp.simplify(poly)
        
    @staticmethod
    def lagrange(x_data, y_data, x_sym=sp.Symbol('x')):
        n = len(x_data)
        poly = 0
        for i in range(n):
            term = y_data[i]
            for j in range(n):
                if i != j:
                    term *= (x_sym - x_data[j]) / (x_data[i] - x_data[j])
            poly += term
        return sp.simplify(poly)
