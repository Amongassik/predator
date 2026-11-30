import numpy as np
from scipy.signal import find_peaks
from models import BaseModel, LotkaVolterra, RosenzweigMacArthur

class Analyzer:
    """Класс для математического анализа моделей."""

    @staticmethod
    def get_equilibria(model: BaseModel) -> dict:
        """
        Находит стационарные точки (равновесия) для конкретной модели.
        Возвращает словарь с точками E0 (тривиальная) и E1 (нетривиальная).
        """
        eq_points = {'E0': (0.0, 0.0), 'E1': None}

        if (isinstance(model, LotkaVolterra)):
            p = model.params
            x_star = p['gamma'] / p['delta']
            y_star = p['alpha'] / p['beta']
            eq_points['E1'] = (x_star, y_star)

        elif isinstance(model, RosenzweigMacArthur):
            p = model.params
            if p['delta'] * p['m'] > p['gamma']:
                x_star = (p['gamma'] * p['a']) / (p['delta'] * p['m'] - p['gamma'])
                if x_star < p['K']:
                    y_star = (p['alpha'] * (p['a'] + x_star) / p['m']) * (1 - x_star / p['K'])
                    eq_points['E1'] = (x_star, y_star)
        
        return eq_points

    @staticmethod
    def get_jacobian(model: BaseModel, x: float, y: float) -> np.ndarray:
        """
        Вычисляет матрицу Якоби (матрицу частных производных) в заданной точке.
        """

        if isinstance(model, LotkaVolterra):
            p = model.params
            alpha, beta = p['alpha'], p['beta']
            delta, gamma = p['delta'], p['gamma']
            return np.array([
                [alpha - beta * y, -beta * x],
                [delta * y, delta * x - gamma]
            ])
        elif isinstance(model, RosenzweigMacArthur):
            p = model.params
            alpha, K, m, a = p['alpha'], p['K'], p['m'], p['a']
            delta, gamma = p['delta'], p['gamma']
            j11 = alpha * (1 - 2 * x / K) - (m * a * y) / ((a + x) ** 2)
            j12 = -(m * x) / (a + x)
            j21 = (delta * m * a * y) / ((a + x) ** 2)
            j22 = (delta * m * x) / (a + x) - gamma
            return np.array([
                [j11, j12],
                [j21, j22]
            ])

    @staticmethod
    def analyze_stability(model: BaseModel, x: float, y: float) -> dict:
        """
        Исследует точку на устойчивость (первый метод Ляпунова).
        Возвращает собственные значения и текстовое описание типа точки.
        """
        J = Analyzer.get_jacobian(model, x, y)
        eigenvalues = np.linalg.eigvals(J)
        
        real_parts = np.real(eigenvalues)
        imag_parts = np.imag(eigenvalues)
        
        if np.all(real_parts > 0):
            point_type = "Неустойчивый узел (Unstable Node)"
        elif np.all(real_parts < 0):
            point_type = "Устойчивый узел (Stable Node)"
        elif real_parts[0] * real_parts[1] < 0:
            point_type = "Седло (Saddle)"
        elif np.allclose(real_parts, 0) and np.any(imag_parts != 0):
            point_type = "Центр (Center)"
        elif np.any(imag_parts != 0):
            if real_parts[0] > 0:
                point_type = "Неустойчивый фокус (Unstable Focus)"
            else:
                point_type = "Устойчивый фокус (Stable Focus)"
        else:
            point_type = "Вырожденный случай (Degenerate)"
            
        return {
            'eigenvalues': eigenvalues,
            'type': point_type,
            'is_stable': np.all(real_parts < 0) or (np.allclose(real_parts, 0) and np.any(imag_parts != 0))
        }

    @staticmethod
    def calculate_stats(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict:
        """
        Считает численную статистику по временным рядам.
        """
        stats = {}
        
        stats['mean_x'] = np.mean(x)
        stats['mean_y'] = np.mean(y)
        stats['amp_x'] = np.max(x) - np.min(x)
        stats['amp_y'] = np.max(y) - np.min(y)

        start_idx = int(len(x) * 0.6) 
        x_late, y_late, t_late = x[start_idx:], y[start_idx:], t[start_idx:]
        
        peaks_x, _ = find_peaks(x_late)
        peaks_y, _ = find_peaks(y_late)
        
        period_x = np.mean(np.diff(t_late[peaks_x])) if len(peaks_x) > 1 else 0
        period_y = np.mean(np.diff(t_late[peaks_y])) if len(peaks_y) > 1 else 0
        
        stats['period_x'] = period_x
        stats['period_y'] = period_y
        
        stats['risk_extinction'] = (np.min(x) < 0.1) or (np.min(y) < 0.1)
        
        return stats

