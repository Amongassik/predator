import numpy as np
from scipy.integrate import solve_ivp
from abc import ABC,abstractmethod

class BaseModel(ABC):
    """
    Абстрактный базовый класс (Интерфейс) для всех математических моделей.
    Принцип ООП: Абстракция и Наследование.
    Он задает общий "скелет" того, что должна уметь любая модель.
    """
    def __init__(self, params: dict, x0: float = 10.0, y0: float = 5.0):
        self.params = params
        self.x0 = x0
        self.y0 = y0

    @abstractmethod
    def derivatives(self, t: float, state: list) -> list:
        """
        Абстрактный метод. Он не имеет реализации здесь.
        Любой класс, который наследуется от BaseModel, ОБЯЗАН переопределить этот метод
        и вернуть правые части дифференциальных уравнений [dx/dt, dy/dt].
        """
        pass

    def simulate(self, t_end: float = 100.0, num_points: int = 2000) -> tuple:
        """
        Универсальный метод для решения системы дифференциальных уравнений.
        """
        t_span = (0, t_end)
        t_eval = np.linspace(0, t_end, num_points) 
        solution = solve_ivp(
            fun=self.derivatives,
            t_span=t_span,
            y0=[self.x0, self.y0],
            t_eval=t_eval,
            method='RK45'
        )

        return solution.t, solution.y[0], solution.y[1]

class LotkaVolterra(BaseModel):
    """
    Классическая модель Лотки-Вольтерра.
    Наследуется от BaseModel.
    Параметры (ожидаются в словаре params):
    alpha - рождаемость жертв, beta - вероятность поедания, 
    delta - КПД хищника, gamma - смертность хищников.
    """
    def derivatives(self, t, state):
        x, y = state

        alpha = self.params['alpha']
        beta = self.params['beta']
        delta = self.params['delta']
        gamma = self.params['gamma']

        dx_dt = alpha * x - beta * x * y
        dy_dt = delta * x * y - gamma * y

        return [dx_dt,dy_dt]

class RosenzweigMacArthur(BaseModel):
    """
    Модифицированная модель Розенцвейга-Макартура.
    Учитывает логистический рост жертв (емкость среды K)
    и насыщение хищника (функция Холлинга II типа с параметрами m и a).
    """
    def derivatives(self, t: float, state: list) -> list:
        x, y = state

        alpha = self.params['alpha']
        K = self.params['K']
        m = self.params['m']
        a = self.params['a']
        delta = self.params['delta']
        gamma = self.params['gamma']

        dx_dt = alpha * x * (1 - x / K) - (m * x * y) / (a + x)
        dy_dt = (delta * m * x * y) / (a + x) - gamma * y

        return [dx_dt, dy_dt]

# if __name__ == "__main__":
#     print("Тестирование моделей...")
    
#     # Тест 1: Классическая модель
#     lv_params = {'alpha': 1.0, 'beta': 0.1, 'delta': 0.05, 'gamma': 0.5}
#     lv_model = LotkaVolterra(lv_params, x0=10, y0=5)
#     t, x, y = lv_model.simulate(t_end=50)
#     print(f"Лотка-Вольтерра: время {t.shape}, x {x.shape}, y {y.shape}")
    
#     # Тест 2: Модифицированная модель
#     rm_params = {'alpha': 1.0, 'K': 100, 'm': 1.2, 'a': 15, 'delta': 0.1, 'gamma': 0.4}
#     rm_model = RosenzweigMacArthur(rm_params, x0=10, y0=5)
#     t2, x2, y2 = rm_model.simulate(t_end=50)
#     print(f"Розенцвейг-Макартур: время {t2.shape}, x2 {x2.shape}, y2 {y2.shape}")

