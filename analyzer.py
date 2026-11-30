import numpy as np
from scipy.signal import find_peaks

from models import BaseModel, LotkaVolterra, RosenzweigMacArthur


class Analyzer:
    """Равновесия, линеаризация и статистика траектории."""

    @staticmethod
    def _coexistence_prey(model: RosenzweigMacArthur):
        p = model.params
        net_growth = p['delta'] * p['m'] - p['gamma']
        if net_growth <= 0:
            return None
        return p['gamma'] * p['a'] / net_growth

    @staticmethod
    def critical_capacity(model: RosenzweigMacArthur):
        x_star = Analyzer._coexistence_prey(model)
        return None if x_star is None else model.params['a'] + 2 * x_star

    @staticmethod
    def get_equilibria(model: BaseModel) -> dict:
        points = {'E0': (0.0, 0.0), 'E1': None}
        p = model.params
        if isinstance(model, LotkaVolterra):
            points['E1'] = (p['gamma'] / p['delta'], p['alpha'] / p['beta'])
        elif isinstance(model, RosenzweigMacArthur):
            points['E2'] = (p['K'], 0.0)
            x_star = Analyzer._coexistence_prey(model)
            if x_star is not None and x_star < p['K'] and not np.isclose(x_star, p['K'], rtol=1e-12, atol=0):
                y_star = p['alpha'] * (p['a'] + x_star) / p['m'] * (1 - x_star / p['K'])
                points['E1'] = (x_star, y_star)
        return points

    @staticmethod
    def get_jacobian(model: BaseModel, x: float, y: float) -> np.ndarray:
        p = model.params
        alpha, delta, gamma = p['alpha'], p['delta'], p['gamma']
        if isinstance(model, LotkaVolterra):
            beta = p['beta']
            return np.array([
                [alpha - beta * y, -beta * x],
                [delta * y, delta * x - gamma],
            ])
        if isinstance(model, RosenzweigMacArthur):
            a = p['a']
            rate = model.consumption(x)
            derivative = p['m'] * a / (a + x) ** 2
            return np.array([
                [alpha * (1 - 2 * x / p['K']) - derivative * y, -rate],
                [delta * derivative * y, delta * rate - gamma],
            ])
        raise TypeError("Для этой модели матрица Якоби не задана.")

    @staticmethod
    def analyze_stability(model: BaseModel, x: float, y: float) -> dict:
        jacobian = Analyzer.get_jacobian(model, x, y)
        eigenvalues = np.linalg.eigvals(jacobian)
        tolerance = 64 * np.finfo(float).eps * max(1.0, np.linalg.norm(jacobian, ord=np.inf))
        real_parts = eigenvalues.real
        has_imaginary = np.any(np.abs(eigenvalues.imag) > tolerance)
        negative = bool(np.all(real_parts < -tolerance))
        positive = bool(np.all(real_parts > tolerance))
        center = False

        if negative:
            point_type = "Устойчивый фокус" if has_imaginary else "Устойчивый узел"
        elif positive:
            point_type = "Неустойчивый фокус" if has_imaginary else "Неустойчивый узел"
        elif real_parts.min() < -tolerance and real_parts.max() > tolerance:
            point_type = "Седло"
        elif has_imaginary:
            center = isinstance(model, LotkaVolterra)
            point_type = "Центр" if center else "Критический случай (линеаризация)"
        else:
            point_type = "Нулевое собственное значение"

        return {'eigenvalues': eigenvalues, 'type': point_type, 'is_stable': negative or center}

    @staticmethod
    def calculate_stats(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
        """Размах, средние и период по выраженным пикам последних 40 % ряда."""
        stats = {}
        start = int(len(t) * 0.6)
        for label, series in (('x', x), ('y', y)):
            amplitude = float(np.ptp(series))
            stats[f'mean_{label}'] = float(np.mean(series))
            stats[f'amp_{label}'] = amplitude
            peaks, _ = find_peaks(series[start:], prominence=max(1e-8, amplitude * 0.002))
            stats[f'period_{label}'] = float(np.mean(np.diff(t[start:][peaks]))) if len(peaks) > 1 else 0.0
        stats['risk_extinction'] = bool(min(x.min(), y.min()) < 0.1)
        return stats
