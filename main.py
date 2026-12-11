
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button


# ============================================================
# FIZEAU VIRTUAL LAB 2.0
# Генератор искусственных оптических поверхностей
# ============================================================

# ------------------------------------------------------------
# 1. ОСНОВНЫЕ ПАРАМЕТРЫ
# ------------------------------------------------------------

WAVELENGTH = 632.8e-9
DIAMETER = 20e-3
N = 180

HALF_SIZE = DIAMETER / 2

x = np.linspace(-HALF_SIZE, HALF_SIZE, N)
y = np.linspace(-HALF_SIZE, HALF_SIZE, N)

X, Y = np.meshgrid(x, y)

Xn = X / HALF_SIZE
Yn = Y / HALF_SIZE

R = np.sqrt(Xn**2 + Yn**2)

aperture = R <= 1.0

X_mm = X * 1e3
Y_mm = Y * 1e3

step = 4

Xs = X_mm[::step, ::step]
Ys = Y_mm[::step, ::step]


# ------------------------------------------------------------
# 2. ЗАГОТОВКА СЛУЧАЙНОЙ ШЕРОХОВАТОСТИ
# ------------------------------------------------------------

# Создаём случайное поле один раз.
# При перемещении слайдера структура шума сохраняется.

rng = np.random.default_rng(42)

raw_noise = rng.normal(0, 1, (N, N))

fx = np.fft.fftfreq(N, d=x[1] - x[0])
fy = np.fft.fftfreq(N, d=y[1] - y[0])

FX, FY = np.meshgrid(fx, fy)

FREQUENCY_SQUARED = FX**2 + FY**2


def generate_roughness(amplitude, correlation):

    # Фильтрация случайного поля в частотной области.
    # correlation задаёт характерный размер неровностей.

    correlation_m = correlation * 1e-3

    filter_mask = np.exp(
        -2 * np.pi**2 *
        correlation_m**2 *
        FREQUENCY_SQUARED
    )

    spectrum = np.fft.fft2(raw_noise)

    filtered = np.fft.ifft2(
        spectrum * filter_mask
    ).real

    # Нормируем шероховатость по RMS
    # внутри круглой апертуры.

    values = filtered[aperture]

    rms = np.sqrt(np.mean(values**2))

    if rms > 0:
        filtered /= rms

    return amplitude * 1e-9 * filtered


# ------------------------------------------------------------
# 3. ИДЕАЛЬНАЯ ЭТАЛОННАЯ ПОВЕРХНОСТЬ
# ------------------------------------------------------------

def reference_surface():

    return np.zeros_like(X)


# ------------------------------------------------------------
# 4. МОДЕЛЬ ИССЛЕДУЕМОЙ ПОВЕРХНОСТИ
# ------------------------------------------------------------

def test_surface(
    tilt_x,
    tilt_y,
    piston,
    power,
    astigmatism,
    coma,
    defect,

    roughness,
    roughness_scale,

    waviness,
    waviness_frequency,

    scratch_depth,
    scratch_angle,

    pits
):

    # --------------------------------------------------------
    # 4.1 НАКЛОН
    # --------------------------------------------------------

    tilt = (
        tilt_x * WAVELENGTH * Xn / 2
        +
        tilt_y * WAVELENGTH * Yn / 2
    )

    # --------------------------------------------------------
    # 4.2 ПОСТОЯННОЕ СМЕЩЕНИЕ
    # --------------------------------------------------------

    offset = np.full_like(
        X,
        piston * 1e-9
    )

    # --------------------------------------------------------
    # 4.3 СФЕРИЧЕСКАЯ ОШИБКА
    # --------------------------------------------------------

    spherical = (
        power * WAVELENGTH * R**2 / 2
    )

    # --------------------------------------------------------
    # 4.4 АСТИГМАТИЗМ
    # --------------------------------------------------------

    astig = (
        astigmatism
        * WAVELENGTH / 2
        * (Xn**2 - Yn**2)
    )

    # --------------------------------------------------------
    # 4.5 КОМА
    # --------------------------------------------------------

    coma_surface = (
        coma
        * WAVELENGTH / 2
        * Xn
        * (3 * R**2 - 2)
    )

    # --------------------------------------------------------
    # 4.6 ЦЕНТРАЛЬНЫЙ ЛОКАЛЬНЫЙ ДЕФЕКТ
    # --------------------------------------------------------

    defect_width = 0.12

    central_defect = (
        defect * 1e-9
        * np.exp(
            -(R / defect_width)**2
        )
    )

    # --------------------------------------------------------
    # 4.7 МИКРОШЕРОХОВАТОСТЬ
    # --------------------------------------------------------

    roughness_surface = generate_roughness(
        roughness,
        roughness_scale
    )

    # --------------------------------------------------------
    # 4.8 ВОЛНИСТОСТЬ
    # --------------------------------------------------------

    # Пространственная периодическая составляющая.
    # Частота задаётся количеством периодов
    # от одного края до другого.

    waviness_surface = (
        waviness * 1e-9
        * np.sin(
            2 * np.pi
            * waviness_frequency
            * (Xn + 0.35 * Yn)
        )
    )

    # --------------------------------------------------------
    # 4.9 ЦАРАПИНЫ
    # --------------------------------------------------------

    angle = np.deg2rad(scratch_angle)

    # Поворачиваем координаты
    u = (
        Xn * np.cos(angle)
        + Yn * np.sin(angle)
    )

    v = (
        -Xn * np.sin(angle)
        + Yn * np.cos(angle)
    )

    # Три параллельные царапины
    scratch_offsets = [-0.32, 0.0, 0.32]

    scratch_shape = np.zeros_like(X)

    for position in scratch_offsets:

        transverse = np.exp(
            -((v - position) / 0.018)**2
        )

        longitudinal = np.exp(
            -(u / 0.85)**8
        )

        scratch_shape += (
            transverse * longitudinal
        )

    scratches = (
        -scratch_depth
        * 1e-9
        * scratch_shape
    )

    # --------------------------------------------------------
    # 4.10 ЛОКАЛЬНЫЕ МИКРОДЕФЕКТЫ / ПИТТИНГИ
    # --------------------------------------------------------

    pit_positions = [
        (-0.45, -0.30),
        (0.40, -0.35),
        (0.35, 0.40),
        (-0.35, 0.45),
        (0.0, -0.55),
        (0.55, 0.05)
    ]

    pits_surface = np.zeros_like(X)

    pit_width = 0.035

    for px, py in pit_positions:

        distance = (
            (Xn - px)**2
            +
            (Yn - py)**2
        )

        pits_surface += (
            -pits * 1e-9
            * np.exp(
                -distance / (2 * pit_width**2)
            )
        )

    # --------------------------------------------------------
    # 4.11 СУММИРОВАНИЕ ВСЕХ СОСТАВЛЯЮЩИХ
    # --------------------------------------------------------

    height = (
        tilt
        + offset
        + spherical
        + astig
        + coma_surface
        + central_defect
        + roughness_surface
        + waviness_surface
        + scratches
        + pits_surface
    )

    return height


# ------------------------------------------------------------
# 5. РАСЧЁТ ИНТЕРФЕРЕНЦИИ
# ------------------------------------------------------------

def calculate_wavefronts(*parameters):

    reference = reference_surface()

    test = test_surface(*parameters)

    height_difference = test - reference

    # Отражённый свет
    opd = 2 * height_difference

    phase = (
        2 * np.pi
        * opd
        / WAVELENGTH
    )

    E_reference = np.ones_like(
        X,
        dtype=complex
    )

    E_test = np.exp(1j * phase)

    intensity = (
        np.abs(E_reference + E_test)**2
        / 4
    )

    return reference, opd, phase, intensity


# ------------------------------------------------------------
# 6. НАЧАЛЬНЫЕ ПАРАМЕТРЫ
# ------------------------------------------------------------

initial_values = [
    0.5,     # Tilt X
    0.0,     # Tilt Y
    0.0,     # Piston
    0.0,     # Power
    0.0,     # Astigmatism
    0.0,     # Coma
    0.0,     # Central defect

    0.0,     # Roughness RMS
    0.25,    # Roughness scale

    0.0,     # Waviness amplitude
    5.0,     # Waviness frequency

    0.0,     # Scratch depth
    30.0,    # Scratch angle

    0.0      # Pits depth
]


# ------------------------------------------------------------
# 7. СОЗДАНИЕ ОКНА
# ------------------------------------------------------------

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(16, 12),
    facecolor="#111522"
)

fig.canvas.manager.set_window_title(
    "Fizeau Virtual Lab 2.0"
)

fig.suptitle(
    "FIZEAU VIRTUAL LAB 2.0",
    fontsize=20,
    fontweight="bold",
    color="#dce8ff"
)


# ------------------------------------------------------------
# 8. ГРАФИЧЕСКИЕ ОБЛАСТИ
# ------------------------------------------------------------

ax_ref = fig.add_axes(
    [0.04, 0.64, 0.42, 0.28],
    projection="3d"
)

ax_test = fig.add_axes(
    [0.54, 0.64, 0.42, 0.28],
    projection="3d"
)

ax_phase = fig.add_axes(
    [0.04, 0.47, 0.42, 0.14]
)

ax_interference = fig.add_axes(
    [0.54, 0.47, 0.42, 0.14]
)


# ------------------------------------------------------------
# 9. ПЕРВОНАЧАЛЬНОЕ ОТОБРАЖЕНИЕ
# ------------------------------------------------------------

initial_result = calculate_wavefronts(
    *initial_values
)

reference, opd, phase, intensity = initial_result

ref_surface = ax_ref.plot_surface(
    Xs,
    Ys,
    reference[::step, ::step] * 1e9,
    cmap="winter",
    edgecolor="none"
)

test_surface_plot = ax_test.plot_surface(
    Xs,
    Ys,
    opd[::step, ::step] * 1e9,
    cmap="plasma",
    edgecolor="none"
)


def setup_3d(ax, title, color):

    ax.set_title(
        title,
        color=color,
        fontsize=11
    )

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("OPD (nm)")


setup_3d(
    ax_ref,
    "REFERENCE WAVEFRONT",
    "#75cfff"
)

setup_3d(
    ax_test,
    "TEST WAVEFRONT",
    "#ffbd80"
)


extent = [
    -HALF_SIZE * 1e3,
    HALF_SIZE * 1e3,
    -HALF_SIZE * 1e3,
    HALF_SIZE * 1e3
]

phase_image = ax_phase.imshow(
    phase,
    extent=extent,
    origin="lower",
    cmap="twilight",
    aspect="equal"
)

ax_phase.set_title(
    "PHASE DIFFERENCE",
    color="#c6a5ff"
)

intensity_image = ax_interference.imshow(
    intensity,
    extent=extent,
    origin="lower",
    cmap="gray",
    vmin=0,
    vmax=1,
    aspect="equal"
)

ax_interference.set_title(
    "INTERFEROGRAM",
    color="white"
)


for ax in [ax_phase, ax_interference]:

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")


# ------------------------------------------------------------
# 10. СОЗДАНИЕ ПОЛЗУНКОВ
# ------------------------------------------------------------

slider_color = "#26344c"

slider_definitions = [

    # Левая колонка: геометрия

    ("Tilt X (waves)", -3, 3),
    ("Tilt Y (waves)", -3, 3),
    ("Piston (nm)", -500, 500),
    ("Power (waves)", -3, 3),
    ("Astigmatism (waves)", -3, 3),
    ("Coma (waves)", -3, 3),
    ("Central defect (nm)", -300, 300),

    # Правая колонка: реальные дефекты

    ("Roughness RMS (nm)", 0, 100),
    ("Roughness scale (mm)", 0.05, 1.0),
    ("Waviness (nm)", 0, 300),
    ("Waviness frequency", 1, 20),
    ("Scratch depth (nm)", 0, 500),
    ("Scratch angle (deg)", 0, 180),
    ("Pits depth (nm)", 0, 300)
]


sliders = []

for i, (label, vmin, vmax) in enumerate(
    slider_definitions
):

    if i < 7:
        column = 0
        row = i
    else:
        column = 1
        row = i - 7

    x_position = 0.13 if column == 0 else 0.63

    y_position = 0.40 - row * 0.052

    ax_slider = fig.add_axes(
        [
            x_position,
            y_position,
            0.30,
            0.015
        ]
    )

    slider = Slider(
        ax_slider,
        label,
        vmin,
        vmax,
        valinit=initial_values[i],
        color="#35b8d0"
    )

    ax_slider.set_facecolor(slider_color)

    sliders.append(slider)


# ------------------------------------------------------------
# 11. ОБНОВЛЕНИЕ ГРАФИКОВ
# ------------------------------------------------------------

def update(val=None):

    parameters = [
        slider.val
        for slider in sliders
    ]

    reference, opd, phase, intensity = (
        calculate_wavefronts(*parameters)
    )

    # Удаляем старые 3D-поверхности
    ax_ref.clear()
    ax_test.clear()

    # Отображаем только круглую апертуру
    ref_display = np.where(
        aperture,
        reference,
        np.nan
    )

    opd_display = np.where(
        aperture,
        opd,
        np.nan
    )

    ax_ref.plot_surface(
        Xs,
        Ys,
        ref_display[::step, ::step] * 1e9,
        cmap="winter",
        edgecolor="none"
    )

    ax_test.plot_surface(
        Xs,
        Ys,
        opd_display[::step, ::step] * 1e9,
        cmap="plasma",
        edgecolor="none"
    )

    setup_3d(
        ax_ref,
        "REFERENCE WAVEFRONT",
        "#75cfff"
    )

    setup_3d(
        ax_test,
        "TEST WAVEFRONT",
        "#ffbd80"
    )

    # Обновляем двумерные карты

    phase_image.set_data(phase)

    intensity_image.set_data(
        np.where(aperture, intensity, 0)
    )

    # Численные характеристики

    opd_values = opd[aperture]

    opd_pv = (
        np.max(opd_values)
        -
        np.min(opd_values)
    )

    opd_rms = np.sqrt(
        np.mean(
            (opd_values - np.mean(opd_values))**2
        )
    )

    phase_pv = (
        np.max(phase[aperture])
        -
        np.min(phase[aperture])
    )

    fig.suptitle(
        "FIZEAU VIRTUAL LAB 2.0  |  "
        f"OPD PV: {opd_pv * 1e9:.2f} nm  |  "
        f"OPD RMS: {opd_rms * 1e9:.2f} nm  |  "
        f"PHASE PV: {phase_pv / (2*np.pi):.2f} waves",
        fontsize=14,
        color="#dce8ff"
    )

    fig.canvas.draw_idle()


# ------------------------------------------------------------
# 12. КНОПКА СБРОСА
# ------------------------------------------------------------

ax_reset = fig.add_axes(
    [0.45, 0.025, 0.10, 0.04]
)

btn_reset = Button(
    ax_reset,
    "RESET",
    color="#29425d",
    hovercolor="#3979a9"
)


def reset(event):

    for slider in sliders:
        slider.reset()


btn_reset.on_clicked(reset)


# ------------------------------------------------------------
# 13. ПОДКЛЮЧЕНИЕ ПОЛЗУНКОВ
# ------------------------------------------------------------

for slider in sliders:

    slider.on_changed(update)


# ------------------------------------------------------------
# 14. ЗАПУСК
# ------------------------------------------------------------

update()

plt.show()

