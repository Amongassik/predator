from abc import ABC, abstractmethod

import numpy as np
from scipy.integrate import solve_ivp


class BaseModel(ABC):
    """Общий интерфейс и численное решение моделей."""

    def __init__(self, params: dict, x0: float = 10.0, y0: float = 5.0):
        self.params = params
        self.x0 = x0
        self.y0 = y0

    @abstractmethod
    def derivatives(self, t: float, state: list) -> list:
        """Вернуть производные численностей жертв и хищников."""

    def simulate(self, t_end: float = 100.0, num_points: int = 2000) -> tuple:
        if not np.isfinite(t_end) or t_end <= 0 or num_points < 2:
            raise ValueError("Задайте положительный интервал и не менее двух точек.")
        initial = np.array([self.x0, self.y0], dtype=float)
        if not np.isfinite(initial).all() or np.any(initial < 0):
            raise ValueError("Начальные численности должны быть конечными и неотрицательными.")

        solution = solve_ivp(
            fun=self.derivatives,
            t_span=(0, t_end),
            y0=initial,
            t_eval=np.linspace(0, t_end, num_points),
            method='RK45',
            rtol=1e-9,
            atol=1e-11,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        if not np.isfinite(solution.y).all() or np.any(solution.y < -1e-9):
            raise RuntimeError("Численный расчёт вышел за допустимые границы численностей.")
        x, y = np.maximum(solution.y, 0)
        return solution.t, x, y


class LotkaVolterra(BaseModel):
    """Классическая модель с линейным потреблением жертв."""

    def derivatives(self, t, state):
        x, y = state
        p = self.params
        return [x * (p['alpha'] - p['beta'] * y), y * (p['delta'] * x - p['gamma'])]

    def relative_first_integral(self, prey_ratio, predator_ratio):
        """Значение первого интеграла относительно минимума в E1."""
        p = self.params
        return (
            p['gamma'] * (prey_ratio - 1 - np.log(prey_ratio))
            + p['alpha'] * (predator_ratio - 1 - np.log(predator_ratio))
        )


class RosenzweigMacArthur(BaseModel):
    """Модель с ёмкостью среды и насыщением потребления."""

    def consumption(self, x):
        """Потребление на одного хищника по Холлингу II."""
        return self.params['m'] * x / (self.params['a'] + x)

    def derivatives(self, t, state):
        x, y = state
        p = self.params
        consumed = self.consumption(x) * y
        dx_dt = p['alpha'] * x * (1 - x / p['K']) - consumed
        dy_dt = p['delta'] * consumed - p['gamma'] * y
        return [dx_dt, dy_dt]
