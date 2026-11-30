import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QTabWidget,
    QTextEdit, QVBoxLayout, QWidget,
)

from analyzer import Analyzer
from models import LotkaVolterra, RosenzweigMacArthur


PARAMETERS = [
    ('alpha', 'Рост жертв α', 1.0, 0.1, 5.0, 0.1),
    ('beta', 'Поедание β', 0.5, 0.01, 2.0, 0.01),
    ('delta', 'Прирост хищников δ', 0.4, 0.01, 2.0, 0.05),
    ('gamma', 'Смертность хищников γ', 1.0, 0.01, 2.0, 0.05),
    ('K', 'Ёмкость среды K', 60.0, 1.0, 300.0, 5.0),
    ('m', 'Предельное потребление m', 1.2, 0.1, 5.0, 0.1),
    ('a', 'Полунасыщение a', 15.0, 1.0, 50.0, 1.0),
    ('x0', 'Жертвы x₀', 4.5, 0.0, 300.0, 0.5),
    ('y0', 'Хищники y₀', 2.0, 0.0, 300.0, 0.5),
    ('t_end', 'Интервал до t', 35.0, 1.0, 500.0, 5.0),
]

CLASSIC = {'alpha': 1.0, 'beta': 0.5, 'delta': 0.4, 'gamma': 1.0,
           'x0': 4.5, 'y0': 2.0, 't_end': 35.0}
MODIFIED = {'alpha': 1.0, 'delta': 0.5, 'gamma': 0.4, 'm': 1.2, 'a': 15.0,
            'x0': 10.0, 'y0': 5.0, 't_end': 240.0}
EXPERIMENTS = (
    ('Лотка–Вольтерра', 0, CLASSIC),
    ('Розенцвейг–Макартур · K = 60', 1, {**MODIFIED, 'K': 60.0}),
    ('Розенцвейг–Макартур · K = 100', 1, {**MODIFIED, 'K': 100.0}),
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная работа — Хищники и жертвы")
        self.resize(1180, 730)

        self.timer = QTimer(self, interval=30)
        self.timer.timeout.connect(self.animate)
        self.animation_speed = 1
        self.current_step = 0
        self.t_data = None
        self.model = None
        self.param_widgets = {}

        self.setup_ui()
        self.load_experiment(0)

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        sidebar = QVBoxLayout()
        layout.addLayout(sidebar)

        model_box = QGroupBox("Модель и эксперимент")
        model_box.setFixedWidth(330)
        model_layout = QVBoxLayout(model_box)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["Лотка–Вольтерра", "Розенцвейг–Макартур"])
        self.experiment_combo = QComboBox()
        self.experiment_combo.addItems([item[0] for item in EXPERIMENTS] + ["Свои параметры"])
        model_layout.addWidget(self.model_combo)
        model_layout.addWidget(self.experiment_combo)
        sidebar.addWidget(model_box)

        parameters = QGroupBox("Параметры и начальные условия")
        self.params_form = QFormLayout(parameters)
        for key, label, default, minimum, maximum, step in PARAMETERS:
            field = QDoubleSpinBox()
            field.setRange(minimum, maximum)
            field.setSingleStep(step)
            field.setValue(default)
            field.setKeyboardTracking(False)
            self.params_form.addRow(label, field)
            self.param_widgets[key] = field
            field.valueChanged.connect(self.on_params_changed)
        sidebar.addWidget(parameters)

        buttons = QHBoxLayout()
        self.btn_play = QPushButton("Старт")
        self.btn_reset = QPushButton("Сброс")
        self.btn_full = QPushButton("Весь расчёт")
        for button in (self.btn_play, self.btn_reset, self.btn_full):
            buttons.addWidget(button)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_reset.clicked.connect(self.reset_experiment)
        self.btn_full.clicked.connect(self.show_full_run)
        sidebar.addLayout(buttons)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Скорость"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 5)
        self.speed_slider.setValue(self.animation_speed)
        self.speed_slider.valueChanged.connect(self.change_speed)
        controls.addWidget(self.speed_slider)
        self.time_label = QLabel()
        controls.addWidget(self.time_label)
        sidebar.addLayout(controls)

        self.stats_text = QTextEdit(readOnly=True)
        self.stats_text.setMinimumHeight(155)
        sidebar.addWidget(self.stats_text, stretch=1)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)
        self.time_canvas, self.ax_time = self.add_plot("Динамика во времени")
        self.phase_canvas, self.ax_phase = self.add_plot("Фазовый портрет")
        self.holling_canvas, self.ax_holling = self.add_plot("Функция Холлинга II")
        self.model_combo.currentIndexChanged.connect(self.on_model_change)
        self.experiment_combo.currentIndexChanged.connect(self.load_experiment)

    def add_plot(self, label):
        figure = Figure(layout='constrained', dpi=100)
        canvas = FigureCanvas(figure)
        self.tabs.addTab(canvas, label)
        return canvas, figure.add_subplot()

    def update_model_fields(self):
        classic = self.model_combo.currentIndex() == 0
        self.params_form.setRowVisible(self.param_widgets['beta'], classic)
        for key in ('K', 'm', 'a'):
            self.params_form.setRowVisible(self.param_widgets[key], not classic)
        self.tabs.setTabVisible(self.tabs.indexOf(self.holling_canvas), not classic)

    def load_experiment(self, index):
        if index >= len(EXPERIMENTS):
            return
        _, model_index, parameters = EXPERIMENTS[index]
        with QSignalBlocker(self.model_combo):
            self.model_combo.setCurrentIndex(model_index)
        for key, value in parameters.items():
            field = self.param_widgets[key]
            with QSignalBlocker(field):
                field.setValue(value)
        self.update_model_fields()
        self.calculate_data()

    def on_model_change(self, index):
        self.update_model_fields()
        self.on_params_changed()

    def on_params_changed(self):
        with QSignalBlocker(self.experiment_combo):
            self.experiment_combo.setCurrentIndex(len(EXPERIMENTS))
        self.calculate_data()

    def calculate_data(self):
        self.stop_animation()
        parameters = {key: widget.value() for key, widget in self.param_widgets.items()}
        x0, y0, t_end = (parameters.pop(key) for key in ('x0', 'y0', 't_end'))
        model_class = (LotkaVolterra, RosenzweigMacArthur)[self.model_combo.currentIndex()]
        self.model = model_class(parameters, x0, y0)
        try:
            sample_count = min(24001, round(t_end * 100) + 1)
            self.t_data, self.x_data, self.y_data = self.model.simulate(t_end, sample_count)
        except (ValueError, RuntimeError) as error:
            self.t_data = None
            self.stats_text.setPlainText(f"Ошибка расчёта: {error}")
            self.time_label.clear()
            for axes in (self.ax_time, self.ax_phase, self.ax_holling):
                axes.clear()
                axes.figure.canvas.draw_idle()
        else:
            self.equilibria = Analyzer.get_equilibria(self.model)
            self.draw_static_elements()
            self.update_stats()
            self.show_full_run()
        for button in (self.btn_play, self.btn_reset, self.btn_full):
            button.setEnabled(self.t_data is not None)

    def draw_static_elements(self):
        self.ax_time.clear()
        self.line_x, = self.ax_time.plot([], [], '#2467a7', lw=1.65, label='Жертвы x(t)')
        self.line_y, = self.ax_time.plot([], [], '#bd551d', lw=1.65, label='Хищники y(t)')
        self.ax_time.set(title='Динамика популяций', xlabel='Время t', ylabel='Численность')
        self.ax_time.set_xlim(0, self.t_data[-1])
        self.ax_time.set_ylim(0, 1.12 * max(self.x_data.max(), self.y_data.max(), 1))
        self.ax_time.grid(alpha=0.24)
        self.ax_time.legend(loc='upper right')

        self.ax_phase.clear()
        self.ax_phase.set(title='Фазовый портрет', xlabel='Численность жертв x',
                          ylabel='Численность хищников y')
        self.ax_phase.grid(alpha=0.24)
        self.line_phase, = self.ax_phase.plot([], [], color='#753994', lw=1.6, label='Траектория')
        self.point_current, = self.ax_phase.plot([], [], 'o', color='#26212d', ms=4, label='Текущее состояние')
        colors = {'E0': '#b84d37', 'E1': '#1c7b61', 'E2': '#3270aa'}
        for name, coordinates in self.equilibria.items():
            if coordinates is not None:
                x, y = coordinates
                self.ax_phase.plot(x, y, 'o', color=colors[name], ms=6,
                                   label=f'{name} ({x:.2f}; {y:.2f})')
        self.ax_phase.update_datalim(np.column_stack((self.x_data, self.y_data)))
        if isinstance(self.model, LotkaVolterra):
            self.plot_classic_orbits()
        else:
            self.plot_holling()
        self.ax_phase.autoscale_view()
        self.ax_phase.legend(loc='upper right', fontsize=9)

    def plot_classic_orbits(self):
        x_star, y_star = self.equilibria['E1']
        test_ratios = np.array([1.14, 1.30, 1.49, 1.70, 1.94])
        levels = np.asarray(self.model.relative_first_integral(test_ratios, 1.0))
        alpha, gamma = self.model.params['alpha'], self.model.params['gamma']
        x_extent, y_extent = levels[-1] / gamma, levels[-1] / alpha
        ratios_x = np.geomspace(np.exp(-1-x_extent), 2*(1+x_extent), 450)
        ratios_y = np.geomspace(np.exp(-1-y_extent), 2*(1+y_extent), 450)
        energy = self.model.relative_first_integral(ratios_x[None, :], ratios_y[:, None])
        self.ax_phase.contour(x_star * ratios_x, y_star * ratios_y, energy,
                              levels=levels, cmap='viridis', alpha=0.8, linewidths=1.0)

    def plot_holling(self):
        self.ax_holling.clear()
        p = self.model.params
        prey = np.linspace(0, max(p['K'], 5 * p['a']), 500)
        self.ax_holling.plot(prey, self.model.consumption(prey), color='#2467a7', lw=2,
                             label='Потребление f(x)')
        self.ax_holling.axhline(p['m'], linestyle='--', color='#5f6671', label=f"Предел m = {p['m']:g}")
        self.ax_holling.plot(p['a'], p['m'] / 2, 'o', color='#bd551d', label='f(a) = m/2')
        self.ax_holling.set(title='Насыщение потребления по Холлингу II',
                             xlabel='Численность жертв x', ylabel='Потребление на одного хищника')
        self.ax_holling.set_ylim(bottom=0)
        self.ax_holling.grid(alpha=0.24)
        self.ax_holling.legend()
        self.holling_canvas.draw_idle()

    def stop_animation(self):
        self.timer.stop()
        self.btn_play.setText("Старт")

    def toggle_play(self):
        if self.t_data is None:
            return
        if self.timer.isActive():
            self.stop_animation()
            return
        if self.current_step == len(self.t_data) - 1:
            self.current_step = 0
            self.update_frame()
        self.timer.start()
        self.btn_play.setText("Пауза")

    def reset_experiment(self):
        self.stop_animation()
        self.current_step = 0
        self.update_frame()

    def show_full_run(self):
        self.stop_animation()
        self.current_step = len(self.t_data) - 1
        self.update_frame()

    def change_speed(self, value):
        self.animation_speed = value

    def animate(self):
        last = len(self.t_data) - 1
        step = max(1, round(last * self.animation_speed / 300))
        self.current_step = min(self.current_step + step, last)
        if self.current_step == last:
            self.stop_animation()
        self.update_frame()

    def update_frame(self):
        end = self.current_step + 1
        t, x, y = self.t_data[:end], self.x_data[:end], self.y_data[:end]
        self.line_x.set_data(t, x)
        self.line_y.set_data(t, y)
        self.line_phase.set_data(x, y)
        self.point_current.set_data([x[-1]], [y[-1]])
        self.time_label.setText(f't = {t[-1]:.2f}')
        self.time_canvas.draw_idle()
        self.phase_canvas.draw_idle()

    def update_stats(self):
        stats = Analyzer.calculate_stats(self.t_data, self.x_data, self.y_data)
        lines = ["<b>Стационарные точки</b>"]
        for name, coordinates in self.equilibria.items():
            if coordinates is None:
                lines.append(f'{name}: отсутствует')
                continue
            info = Analyzer.analyze_stability(self.model, *coordinates)
            x, y = coordinates
            lines.append(f'{name} ({x:.2f}; {y:.2f}) — {info["type"]}')
            if name != 'E0':
                values = ', '.join(f'{eigenvalue:.4g}'.replace('j', 'i') for eigenvalue in info['eigenvalues'])
                lines.append(f'λ: {values}')
        if isinstance(self.model, RosenzweigMacArthur):
            critical = Analyzer.critical_capacity(self.model)
            if critical is not None:
                lines.append(f'Порог устойчивости Kкр = {critical:.2f}')
        lines += [
            '',
            f'<b>Средние</b> x = {stats["mean_x"]:.2f}, y = {stats["mean_y"]:.2f}',
            f'<b>Размах</b> x = {stats["amp_x"]:.2f}, y = {stats["amp_y"]:.2f}',
        ]
        period = stats['period_x']
        lines.append(f'<b>Период жертв</b> {period:.2f}' if period else '<b>Период жертв</b> выраженных пиков нет')
        if stats['risk_extinction']:
            lines.append('<b>Минимальная численность ниже 0,1</b>')
        self.stats_text.setHtml('<br>'.join(lines))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    print("Лабораторная работа запущена. Выберите эксперимент в открытом окне.", flush=True)
    sys.exit(app.exec())
