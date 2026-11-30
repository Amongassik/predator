# main.py
import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QComboBox, QPushButton, QGroupBox, 
                             QFormLayout, QDoubleSpinBox, QTextEdit, QTabWidget, QSlider, QLabel)
from PyQt6.QtCore import Qt, QTimer
import matplotlib
matplotlib.use('QtAgg') 
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from models import LotkaVolterra, RosenzweigMacArthur
from analyzer import Analyzer

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная работа: Динамика Хищник-Жертва")
        self.resize(1300, 850)

        # --- Состояние для анимации ---
        self.timer = QTimer()
        self.timer.timeout.connect(self.animate)
        self.is_playing = False
        self.current_step = 0
        self.t_data, self.x_data, self.y_data = None, None, None
        self.model = None
        
        # Настройки "осциллографа"
        self.time_window = 200.0 # Сколько времени показывать на графике одновременно
        self.animation_speed = 5  # Сколько точек данных пролетает за один тик таймера

        self.param_widgets = {}
        self.setup_ui()
        
        # Первоначальный расчет (без запуска анимации)
        self.calculate_data()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # --- ЛЕВАЯ ПАНЕЛЬ ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(380)

        # 1. Выбор модели
        model_group = QGroupBox("Выбор модели")
        model_layout = QVBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItems(["Классическая (Лотка-Вольтерра)", "Модифицированная (Розенцвейг-Макартур)"])
        self.model_combo.currentIndexChanged.connect(self.on_model_change)
        model_layout.addWidget(self.model_combo)
        model_group.setLayout(model_layout)
        left_layout.addWidget(model_group)

        # 2. Параметры
        self.params_group = QGroupBox("Параметры системы")
        self.params_form = QFormLayout()
        params_list = [
            ('alpha', 'Рождаемость жертв (α)', 1.0, 0.1, 5.0, 0.1),
            ('beta', 'Поедание (β)', 0.1, 0.01, 2.0, 0.01),
            ('delta', 'КПД хищника (δ)', 0.5, 0.01, 2.0, 0.05),
            ('gamma', 'Смертность хищника (γ)', 0.4, 0.01, 2.0, 0.05),
            ('K', 'Емкость среды (K)', 100.0, 10.0, 300.0, 5.0),
            ('m', 'Скорость поедания (m)', 1.2, 0.1, 5.0, 0.1),
            ('a', 'Константа насыщения (a)', 15.0, 1.0, 50.0, 1.0)
        ]

        for key, label, default, min_val, max_val, step in params_list:
            spinbox = QDoubleSpinBox()
            spinbox.setRange(min_val, max_val)
            spinbox.setSingleStep(step)
            spinbox.setValue(default)
            spinbox.valueChanged.connect(self.on_params_changed) # Пересчет при изменении параметра
            self.params_form.addRow(label, spinbox)
            self.param_widgets[key] = spinbox
            
        self.params_group.setLayout(self.params_form)
        left_layout.addWidget(self.params_group)

        # 3. Блок управления анимацией
        control_group = QGroupBox("Управление экспериментом")
        control_layout = QVBoxLayout()
        
        # Кнопки
        btn_layout = QHBoxLayout()
        self.btn_play = QPushButton("▶ Старт")
        self.btn_play.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.btn_play.clicked.connect(self.toggle_play)
        
        self.btn_reset = QPushButton("↺ Сброс")
        self.btn_reset.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
        self.btn_reset.clicked.connect(self.reset_experiment)
        
        btn_layout.addWidget(self.btn_play)
        btn_layout.addWidget(self.btn_reset)
        control_layout.addLayout(btn_layout)

        # Ползунок скорости
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Скорость:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 20)
        self.speed_slider.setValue(self.animation_speed)
        self.speed_slider.valueChanged.connect(self.change_speed)
        speed_layout.addWidget(self.speed_slider)
        control_layout.addLayout(speed_layout)

        control_group.setLayout(control_layout)
        left_layout.addWidget(control_group)

        # 4. Статистика
        stats_group = QGroupBox("Анализ и статистика")
        stats_layout = QVBoxLayout()
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setStyleSheet("background-color: #f0f0f0; font-family: Consolas;")
        stats_layout.addWidget(self.stats_text)
        stats_group.setLayout(stats_layout)
        left_layout.addWidget(stats_group)

        main_layout.addWidget(left_panel)

        # --- ПРАВАЯ ПАНЕЛЬ (Графики) ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.tabs = QTabWidget()
        
        # Временные ряды
        self.time_fig = Figure(figsize=(5, 4), dpi=100)
        self.time_canvas = FigureCanvas(self.time_fig)
        self.ax_time = self.time_fig.add_subplot(111)
        
        # Создаем линии ЗАРАНЕЕ (для оптимизации, чтобы не перерисовывать всё)
        self.line_x, = self.ax_time.plot([], [], label='Жертвы (x)', color='#1f77b4', linewidth=2)
        self.line_y, = self.ax_time.plot([], [], label='Хищники (y)', color='#ff7f0e', linewidth=2)
        self.ax_time.set_title("Динамика популяций во времени")
        self.ax_time.set_xlabel("Время (t)")
        self.ax_time.set_ylabel("Численность")
        self.ax_time.legend(loc='upper right')
        self.ax_time.grid(True, linestyle='--', alpha=0.6)
        self.time_fig.tight_layout()
        self.tabs.addTab(self.time_canvas, "Динамика во времени")

        # Фазовый портрет
        self.phase_fig = Figure(figsize=(5, 4), dpi=100)
        self.phase_canvas = FigureCanvas(self.phase_fig)
        self.ax_phase = self.phase_fig.add_subplot(111)
        
        self.line_phase, = self.ax_phase.plot([], [], color='purple', alpha=0.7, linewidth=1.5, label='Траектория')
        self.point_current, = self.ax_phase.plot([], [], 'ko', markersize=5, label='Текущее состояние') # Точка "сейчас"
        
        self.ax_phase.set_title("Фазовый портрет")
        self.ax_phase.set_xlabel("Численность жертв (x)")
        self.ax_phase.set_ylabel("Численность хищников (y)")
        self.ax_phase.legend(loc='upper right')
        self.ax_phase.grid(True, linestyle='--', alpha=0.6)
        self.phase_fig.tight_layout()
        self.tabs.addTab(self.phase_canvas, "Фазовый портрет")

        right_layout.addWidget(self.tabs)
        main_layout.addWidget(right_panel, stretch=1)

        self.on_model_change(0)

    def on_model_change(self, index):
        is_classic = (index == 0)
        for key in ['K', 'm', 'a']:
            self.param_widgets[key].setVisible(not is_classic)
            label = self.params_form.labelForField(self.param_widgets[key])
            if label: label.setVisible(not is_classic)
        self.reset_experiment()

    def on_params_changed(self):
        """Если пользователь крутит параметры, мы ставим на паузу и пересчитываем траекторию"""
        if self.is_playing:
            self.toggle_play() # Ставим на паузу
        self.calculate_data()

    def calculate_data(self):
        """Предварительный расчет всей траектории"""
        try:
            params = {key: widget.value() for key, widget in self.param_widgets.items()}
            if self.model_combo.currentIndex() == 0:
                self.model = LotkaVolterra(params, x0=10.0, y0=5.0)
            else:
                self.model = RosenzweigMacArthur(params, x0=10.0, y0=5.0)

            # Считаем на много шагов вперед (например, 1000 единиц времени)
            self.t_data, self.x_data, self.y_data = self.model.simulate(t_end=10000.0, num_points=100000)
            
            self.current_step = 0
            self.update_stats()
            self.draw_static_elements() # Рисуем точки равновесия
            
            # Показываем начальное состояние
            self.update_frame()
            
        except Exception as e:
            self.stats_text.setText(f"Ошибка: {e}")

    def draw_static_elements(self):
        """Отрисовка того, что не движется (точки равновесия)"""
        self.ax_phase.clear()
        # Заново добавляем линии после clear
        self.line_phase, = self.ax_phase.plot([], [], color='purple', alpha=0.7, linewidth=1.5, label='Траектория')
        self.point_current, = self.ax_phase.plot([], [], 'ko', markersize=5, label='Текущее')
        
        eqs = Analyzer.get_equilibria(self.model)
        if eqs['E0']:
            self.ax_phase.plot(eqs['E0'][0], eqs['E0'][1], 'ro', markersize=6, label='E0 (Седло)')
        if eqs['E1']:
            self.ax_phase.plot(eqs['E1'][0], eqs['E1'][1], 'go', markersize=8, label='E1 (Равновесие)')
            
        self.ax_phase.legend(loc='upper right')
        self.ax_phase.grid(True, linestyle='--', alpha=0.6)

    def toggle_play(self):
        """Обработка кнопки Старт/Пауза"""
        if self.is_playing:
            self.timer.stop()
            self.btn_play.setText("▶ Старт")
            self.btn_play.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        else:
            # Если дошли до конца, начинаем сначала
            if self.current_step >= len(self.t_data) - 1:
                self.current_step = 0
            self.timer.start(30) # 30 мс = ~33 кадра в секунду
            self.btn_play.setText("⏸ Пауза")
            self.btn_play.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold; padding: 10px;")
        
        self.is_playing = not self.is_playing

    def reset_experiment(self):
        """Сброс на начало"""
        self.timer.stop()
        self.is_playing = False
        self.btn_play.setText("▶ Старт")
        self.btn_play.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.current_step = 0
        self.calculate_data()

    def change_speed(self, value):
        self.animation_speed = value

    def animate(self):
        """Вызывается таймером каждый тик"""
        self.current_step += self.animation_speed
        if self.current_step >= len(self.t_data) - 1:
            self.current_step = len(self.t_data) - 1
            self.timer.stop()
            self.is_playing = False
            self.btn_play.setText("▶ Старт")
            self.btn_play.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        
        self.update_frame()

    def update_frame(self):
        """Обновляет данные на графиках (без полной очистки)"""
        idx = self.current_step
        if idx == 0: return

        # 1. Временные ряды (эффект осциллографа)
        current_time = self.t_data[idx]
        self.line_x.set_data(self.t_data[:idx], self.x_data[:idx])
        self.line_y.set_data(self.t_data[:idx], self.y_data[:idx])
        
        # Сдвигаем окно просмотра
        if current_time > self.time_window:
            self.ax_time.set_xlim(current_time - self.time_window, current_time)
        else:
            self.ax_time.set_xlim(0, self.time_window)
            
        # Автомасштаб по Y, чтобы график не вылезал за края
        self.ax_time.relim()
        self.ax_time.autoscale_view(scalex=False, scaley=True)
        self.time_canvas.draw()

        # 2. Фазовый портрет
        self.line_phase.set_data(self.x_data[:idx], self.y_data[:idx])
        self.point_current.set_data([self.x_data[idx]], [self.y_data[idx]])
        
        # Авто-масштабирование фазового портрета, чтобы траектория ВСЕГДА была видна
        self.ax_phase.relim()
        self.ax_phase.autoscale_view()
        self.phase_canvas.draw()

    def update_stats(self):
        """Обновление статистики (считаем по всей траектории)"""
        eqs = Analyzer.get_equilibria(self.model)
        stats = Analyzer.calculate_stats(self.t_data, self.x_data, self.y_data)
        
        text = "<h3>Стационарные точки:</h3>"
        text += f"<b>E0 (0,0):</b> Седло.<br>"
        
        if eqs['E1']:
            stab = Analyzer.analyze_stability(self.model, eqs['E1'][0], eqs['E1'][1])
            text += f"<b>E1 ({eqs['E1'][0]:.2f}, {eqs['E1'][1]:.2f}):</b> {stab['type']}<br>"
            text += f"<i>λ1={stab['eigenvalues'][0]:.3f}, λ2={stab['eigenvalues'][1]:.3f}</i><br>"
        else:
            text += "<b>E1:</b> Отсутствует<br>"
            
        text += "<h3>Статистика:</h3>"
        text += f"Средние: x={stats['mean_x']:.2f}, y={stats['mean_y']:.2f}<br>"
        text += f"Амплитуда: x={stats['amp_x']:.2f}, y={stats['amp_y']:.2f}<br>"
        text += f"Период (жертвы): {stats['period_x']:.2f}<br>"
        
        if stats['risk_extinction']:
            text += "<br><b style='color:red;'>ВНИМАНИЕ: Риск вымирания!</b><br>"
            
        self.stats_text.setHtml(text)

if __name__ == '__main__':    
    app = QApplication(sys.argv)
    app.setStyle("Fusion") 
    window = MainWindow()
    window.show()
    sys.exit(app.exec())