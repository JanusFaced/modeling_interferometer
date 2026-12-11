
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button


# ============================================================
# FIZEAU VIRTUAL LAB 1.0
#
# Простая модель двухволнового интерферометра Физо.
#
# Эталонная поверхность: идеальная плоскость.
# Исследуемая поверхность: плоскость с ошибками формы.
#
# Все расчёты выполняются для отражённого света.
# ============================================================


# ------------------------------------------------------------
# 1. ПАРАМЕТРЫ МОДЕЛИ
# ------------------------------------------------------------

WAVELENGTH = 632.8e-9    # Длина волны лазера, м
DIAMETER = 20e-3         # Диаметр исследуемой области, м
N = 180                  # Количество точек по каждой координате

# Размер области моделирования
HALF_SIZE = DIAMETER / 2


# ------------------------------------------------------------
# 2. СОЗДАНИЕ КООРДИНАТНОЙ СЕТКИ
# ------------------------------------------------------------

x = np.linspace(-HALF_SIZE, HALF_SIZE, N)
y = np.linspace(-HALF_SIZE, HALF_SIZE, N)

X, Y = np.meshgrid(x, y)

# Нормированные координаты от -1 до +1
Xn = X / HALF_SIZE
Yn = Y / HALF_SIZE

# Расстояние от центра
R = np.sqrt(Xn**2 + Yn**2)

# Круглая область образца
aperture = R <= 1.0


# ------------------------------------------------------------
# 3. МОДЕЛЬ ЭТАЛОННОЙ ПОВЕРХНОСТИ
# ------------------------------------------------------------

def reference_surface():

    # Идеальная плоскость
    return np.zeros_like(X)


# ------------------------------------------------------------
# 4. МОДЕЛЬ ИССЛЕДУЕМОЙ ПОВЕРХНОСТИ
# ------------------------------------------------------------

def test_surface(
    tilt_x,
    tilt_y,
    piston,
    power,
    defect
):

    # Все составляющие задаём в метрах.
    # tilt_x и tilt_y — количество волн OPD
    # от центра до края по соответствующей оси.

    # Наклон поверхности.
    # Перемещение поверхности в отражательной схеме
    # удваивает оптическую разность хода.

    tilt = (
        tilt_x * WAVELENGTH * Xn / 2
        +
        tilt_y * WAVELENGTH * Yn / 2
    )

    # Постоянное смещение поверхности
    offset = np.full_like(X, piston * 1e-9)

    # Сферическая составляющая.
    # power задаёт OPD на краю в единицах длины волны.

    spherical = (
        power * WAVELENGTH * R**2 / 2
    )

    # Локальный дефект в центре поверхности.
    # Используем гауссову форму.

    defect_width = 0.12

    local_defect = (
        defect * 1e-9
        * np.exp(-(R / defect_width)**2)
    )

    # Полная высота исследуемой поверхности
    height = tilt + offset + spherical + local_defect

    return height


# ------------------------------------------------------------
# 5. РАСЧЁТ ВОЛНОВЫХ ФРОНТОВ
# ------------------------------------------------------------

def calculate_wavefronts(
    tilt_x,
    tilt_y,
    piston,
    power,
    defect
):

    # Эталонная поверхность
    reference = reference_surface()

    # Исследуемая поверхность
    test = test_surface(
        tilt_x,
        tilt_y,
        piston,
        power,
        defect
    )

    # Разность высот поверхностей
    height_difference = test - reference

    # Оптическая разность хода при отражении
    opd = 2 * height_difference

    # Разность фаз
    phase = 2 * np.pi * opd / WAVELENGTH

    # Комплексные амплитуды двух волн.
    # Для простоты считаем амплитуды одинаковыми и равными 1.

    E_reference = np.ones_like(X, dtype=complex)

    E_test = np.exp(1j * phase)

    # Интерференция двух волн
    intensity = np.abs(
        E_reference + E_test
    )**2 / 4

    return reference, opd, phase, intensity


# ------------------------------------------------------------
# 6. НАЧАЛЬНЫЕ ЗНАЧЕНИЯ
# ------------------------------------------------------------

initial_tilt_x = 0.5
initial_tilt_y = 0.0
initial_piston = 0.0
initial_power = 0.0
initial_defect = 0.0


# ------------------------------------------------------------
# 7. СОЗДАНИЕ ГРАФИЧЕСКОГО ОКНА
# ------------------------------------------------------------

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(15, 10),
    facecolor="#111522"
)

fig.canvas.manager.set_window_title(
    "Fizeau Virtual Lab 1.0"
)

fig.suptitle(
    "FIZEAU VIRTUAL LAB",
    fontsize=19,
    fontweight="bold",
    color="#dce8ff"
)


# Четыре графических области

ax_ref = fig.add_axes(
    [0.04, 0.48, 0.40, 0.34],
    projection="3d"
)

ax_test = fig.add_axes(
    [0.55, 0.48, 0.40, 0.34],
    projection="3d"
)

ax_phase = fig.add_axes(
    [0.04, 0.12, 0.40, 0.28]
)

ax_interference = fig.add_axes(
    [0.55, 0.12, 0.40, 0.28]
)


# ------------------------------------------------------------
# 8. НАСТРОЙКА ВИЗУАЛИЗАЦИИ
# ------------------------------------------------------------

# Координаты для отображения в миллиметрах
X_mm = X * 1e3
Y_mm = Y * 1e3

# Уменьшенная сетка для 3D-графиков
step = 4

Xs = X_mm[::step, ::step]
Ys = Y_mm[::step, ::step]


# Эталонный фронт
ref = reference_surface()

surface_ref = ax_ref.plot_surface(
    Xs,
    Ys,
    ref[::step, ::step] * 1e9,
    cmap="winter",
    edgecolor="none"
)

ax_ref.set_title(
    "REFERENCE WAVEFRONT",
    color="#75cfff"
)

ax_ref.set_xlabel("X (mm)")
ax_ref.set_ylabel("Y (mm)")
ax_ref.set_zlabel("OPD (nm)")


# Исследуемый фронт и остальные изображения
reference, opd, phase, intensity = calculate_wavefronts(
    initial_tilt_x,
    initial_tilt_y,
    initial_piston,
    initial_power,
    initial_defect
)

surface_test = ax_test.plot_surface(
    Xs,
    Ys,
    opd[::step, ::step] * 1e9,
    cmap="plasma",
    edgecolor="none"
)

ax_test.set_title(
    "TEST WAVEFRONT",
    color="#ffbd80"
)

ax_test.set_xlabel("X (mm)")
ax_test.set_ylabel("Y (mm)")
ax_test.set_zlabel("OPD (nm)")


# Карта разности фаз
phase_image = ax_phase.imshow(
    phase,
    extent=[
        -HALF_SIZE * 1e3,
        HALF_SIZE * 1e3,
        -HALF_SIZE * 1e3,
        HALF_SIZE * 1e3
    ],
    origin="lower",
    cmap="twilight",
    aspect="equal"
)

ax_phase.set_title(
    "PHASE DIFFERENCE",
    color="#c6a5ff"
)

ax_phase.set_xlabel("X (mm)")
ax_phase.set_ylabel("Y (mm)")


# Интерферограмма
intensity_image = ax_interference.imshow(
    intensity,
    extent=[
        -HALF_SIZE * 1e3,
        HALF_SIZE * 1e3,
        -HALF_SIZE * 1e3,
        HALF_SIZE * 1e3
    ],
    origin="lower",
    cmap="gray",
    vmin=0,
    vmax=1,
    aspect="equal"
)

ax_interference.set_title(
    "INTERFEROGRAM",
    color="#ffffff"
)

ax_interference.set_xlabel("X (mm)")
ax_interference.set_ylabel("Y (mm)")


# ------------------------------------------------------------
# 9. ПОЛЗУНКИ
# ------------------------------------------------------------

slider_color = "#26344c"

def make_slider(position, label, vmin, vmax, value):

    ax = fig.add_axes(position)

    slider = Slider(
        ax,
        label,
        vmin,
        vmax,
        valinit=value,
        color="#35b8d0"
    )

    ax.set_facecolor(slider_color)

    return slider


s_tilt_x = make_slider(
    [0.13, 0.065, 0.28, 0.018],
    "Tilt X (waves)",
    -3, 3, initial_tilt_x
)

s_tilt_y = make_slider(
    [0.13, 0.035, 0.28, 0.018],
    "Tilt Y (waves)",
    -3, 3, initial_tilt_y
)

s_piston = make_slider(
    [0.63, 0.065, 0.28, 0.018],
    "Piston (nm)",
    -500, 500, initial_piston
)

s_power = make_slider(
    [0.63, 0.035, 0.28, 0.018],
    "Power (waves)",
    -3, 3, initial_power
)

# Для дефекта используем отдельный слайдер
s_defect = make_slider(
    [0.63, 0.005, 0.28, 0.018],
    "Defect (nm)",
    -300, 300, initial_defect
)


# ------------------------------------------------------------
# 10. ОБНОВЛЕНИЕ РАСЧЁТОВ И ГРАФИКОВ
# ------------------------------------------------------------

def update(val=None):

    # Читаем значения ползунков

    tilt_x = s_tilt_x.val
    tilt_y = s_tilt_y.val
    piston = s_piston.val
    power = s_power.val
    defect = s_defect.val

    # Пересчитываем волновые фронты

    reference, opd, phase, intensity = calculate_wavefronts(
        tilt_x,
        tilt_y,
        piston,
        power,
        defect
    )

    # Обновляем 3D-графики.
    # Старые поверхности удаляем и строим новые.

    ax_ref.clear()
    ax_test.clear()

    ax_ref.plot_surface(
        Xs,
        Ys,
        reference[::step, ::step] * 1e9,
        cmap="winter",
        edgecolor="none"
    )

    ax_test.plot_surface(
        Xs,
        Ys,
        opd[::step, ::step] * 1e9,
        cmap="plasma",
        edgecolor="none"
    )

    # Настройки 3D-осей

    ax_ref.set_title(
        "REFERENCE WAVEFRONT",
        color="#75cfff"
    )

    ax_test.set_title(
        "TEST WAVEFRONT",
        color="#ffbd80"
    )

    for ax in [ax_ref, ax_test]:

        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("OPD (nm)")

    # Обновляем карту фазы
    phase_image.set_data(phase)

    # Обновляем интерферограмму
    intensity_image.set_data(intensity)

    # Численные параметры

    opd_pv = (
        np.max(opd[aperture])
        -
        np.min(opd[aperture])
    )

    phase_pv = (
        np.max(phase[aperture])
        -
        np.min(phase[aperture])
    )

    fig.suptitle(
        "FIZEAU VIRTUAL LAB  |  "
        f"OPD PV: {opd_pv*1e9:.2f} nm  |  "
        f"Phase PV: {phase_pv/(2*np.pi):.2f} waves",
        fontsize=15,
        color="#dce8ff"
    )

    fig.canvas.draw_idle()


# ------------------------------------------------------------
# 11. КНОПКА СБРОСА
# ------------------------------------------------------------

ax_reset = fig.add_axes(
    [0.45, 0.025, 0.10, 0.045]
)

btn_reset = Button(
    ax_reset,
    "RESET",
    color="#29425d",
    hovercolor="#3979a9"
)


def reset(event):

    s_tilt_x.reset()
    s_tilt_y.reset()
    s_piston.reset()
    s_power.reset()
    s_defect.reset()


btn_reset.on_clicked(reset)


# ------------------------------------------------------------
# 12. ПОДКЛЮЧЕНИЕ ПОЛЗУНКОВ
# ------------------------------------------------------------

sliders = [
    s_tilt_x,
    s_tilt_y,
    s_piston,
    s_power,
    s_defect
]

for slider in sliders:

    slider.on_changed(update)


# Первоначальный расчёт
update()

# Запуск программы
plt.show()
