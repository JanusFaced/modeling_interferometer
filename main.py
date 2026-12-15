import numpy as np
import matplotlib
matplotlib.use("Agg")  # Без окна: только сохранение файлов
import matplotlib.pyplot as plt
from pathlib import Path


# ------------------------------------------------------------
# 0. ПУТИ ВЫВОДА
# ------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SUBDIRS = {
    "reference": "01_reference",
    "test": "02_test",
    "phase": "03_phase",
    "interferogram": "04_interferogram",
    "statistics": "05_statistics",
}


def ensure_dir(path):
    """Создаёт папку (вместе с родительскими), если её нет. Возвращает путь."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_output_folders():
    """Создаёт корневую папку output и все подпапки."""
    ensure_dir(OUTPUT_DIR)
    for subdir in SUBDIRS.values():
        ensure_dir(OUTPUT_DIR / subdir)


# ------------------------------------------------------------
# 1. ПАРАМЕТРЫ ЭКСПЕРИМЕНТА
# ------------------------------------------------------------

WAVELENGTH = 632.8e-9       # Длина волны, м
DIAMETER = 20e-3            # Диаметр апертуры, м
N = 480                     # Размер сетки N x N
PLOT_STEP = 4               # Прореживание сетки для 3D-графиков
RANDOM_SEED = 42            # Сид для воспроизводимости шероховатости

# Параметры тестовой поверхности
PARAMS = {
    "piston": 0.0,              # Смещение, нм
    "tilt_x": -3.00,            # Наклон по X, волны
    "tilt_y": 0.0,              # Наклон по Y, волны
    "power": -0.5,               # Сферическая ошибка, волны
    "astigmatism": 0.15,         # Астигматизм, волны
    "coma": 0.15,                # Кома, волны
    "defect": 0.0,              # Центральный дефект, нм
    "roughness": 2.0,           # Шероховатость RMS, нм
    "roughness_scale": 0.25,    # Масштаб шероховатости, мм
    "waviness": 0.0,            # Волнистость, нм
    "waviness_frequency": 5.0,  # Число периодов по апертуре
    "scratch_depth": 15.0,       # Глубина царапин, нм
    "scratch_angle": 30.0,      # Угол царапин, градусы
    "pits_depth": 0.0,          # Глубина питтингов, нм
}

PISTON_VALUES = [0, 10, 20, 30, 40, 50]     # Значения смещения для серии, нм

DEFECT_WIDTH = 0.12                         # Ширина центрального дефекта (норм.)
SCRATCH_OFFSETS = [-0.32, 0.0, 0.32]        # Положения царапин (норм.)
SCRATCH_WIDTH = 0.018                       # Ширина царапины (норм.)
PIT_POSITIONS = [
    (-0.45, -0.30),
    (0.40, -0.35),
    (0.35, 0.40),
    (-0.35, 0.45),
    (0.0, -0.55),
    (0.55, 0.05),
]
PIT_WIDTH = 0.035                           # Ширина питтинга (норм.)


# ------------------------------------------------------------
# 2. СЕТКА И АПЕРТУРА
# ------------------------------------------------------------

HALF_SIZE = DIAMETER / 2

x = np.linspace(-HALF_SIZE, HALF_SIZE, N)
y = np.linspace(-HALF_SIZE, HALF_SIZE, N)
X, Y = np.meshgrid(x, y)

Xn = X / HALF_SIZE          # Нормированные координаты [-1, 1]
Yn = Y / HALF_SIZE
R = np.sqrt(Xn**2 + Yn**2)

APERTURE = R <= 1.0

X_MM = X * 1e3
Y_MM = Y * 1e3
Xs = X_MM[::PLOT_STEP, ::PLOT_STEP]
Ys = Y_MM[::PLOT_STEP, ::PLOT_STEP]
EXTENT = [-HALF_SIZE * 1e3, HALF_SIZE * 1e3, -HALF_SIZE * 1e3, HALF_SIZE * 1e3]


# ------------------------------------------------------------
# 3. ЗАГОТОВКА СЛУЧАЙНОЙ ШЕРОХОВАТОСТИ
# ------------------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)
RAW_NOISE = rng.normal(0, 1, (N, N))

fx = np.fft.fftfreq(N, d=x[1] - x[0])
fy = np.fft.fftfreq(N, d=y[1] - y[0])
FX, FY = np.meshgrid(fx, fy)
FREQUENCY_SQUARED = FX**2 + FY**2
RAW_SPECTRUM = np.fft.fft2(RAW_NOISE)


def generate_roughness(amplitude_nm, correlation_mm):
    """Фильтрует случайное поле в частотной области и нормирует RMS по апертуре."""
    correlation_m = correlation_mm * 1e-3

    filter_mask = np.exp(
        -2 * np.pi**2 * correlation_m**2 * FREQUENCY_SQUARED
    )

    filtered = np.fft.ifft2(RAW_SPECTRUM * filter_mask).real

    values = filtered[APERTURE]
    rms = np.sqrt(np.mean(values**2))
    if rms > 0:
        filtered /= rms

    return amplitude_nm * 1e-9 * filtered


# ------------------------------------------------------------
# 4. ЭТАЛОННАЯ ПОВЕРХНОСТЬ
# ------------------------------------------------------------

def reference_surface():
    """Идеальная плоская эталонная поверхность."""
    return np.zeros_like(X)


# ------------------------------------------------------------
# 5. МОДЕЛЬ ТЕСТОВОЙ ПОВЕРХНОСТИ
# ------------------------------------------------------------

def test_surface(p):
    """Строит карту высот тестовой поверхности (м) по словарю параметров p."""

    # Наклон
    tilt = (
        p["tilt_x"] * WAVELENGTH * Xn / 2
        + p["tilt_y"] * WAVELENGTH * Yn / 2
    )

    # Постоянное смещение
    offset = np.full_like(X, p["piston"] * 1e-9)

    # Сферическая ошибка
    spherical = p["power"] * WAVELENGTH * R**2 / 2

    # Астигматизм
    astig = p["astigmatism"] * WAVELENGTH / 2 * (Xn**2 - Yn**2)

    # Кома
    coma = p["coma"] * WAVELENGTH / 2 * Xn * (3 * R**2 - 2)

    # Центральный локальный дефект
    central_defect = (
        p["defect"] * 1e-9
        * np.exp(-(R / DEFECT_WIDTH)**2)
    )

    # Микрошероховатость
    roughness = generate_roughness(
        p["roughness"],
        p["roughness_scale"]
    )

    # Волнистость
    waviness = (
        p["waviness"] * 1e-9
        * np.sin(
            2 * np.pi * p["waviness_frequency"] * (Xn + 0.35 * Yn)
        )
    )

    # Царапины
    angle = np.deg2rad(p["scratch_angle"])
    u = Xn * np.cos(angle) + Yn * np.sin(angle)
    v = -Xn * np.sin(angle) + Yn * np.cos(angle)

    scratch_shape = np.zeros_like(X)
    for position in SCRATCH_OFFSETS:
        transverse = np.exp(-((v - position) / SCRATCH_WIDTH)**2)
        longitudinal = np.exp(-(u / 0.85)**8)
        scratch_shape += transverse * longitudinal

    scratches = -p["scratch_depth"] * 1e-9 * scratch_shape

    # Питтинги
    pits = np.zeros_like(X)
    for px, py in PIT_POSITIONS:
        distance = (Xn - px)**2 + (Yn - py)**2
        pits += (
            -p["pits_depth"] * 1e-9
            * np.exp(-distance / (2 * PIT_WIDTH**2))
        )

    # Суммирование всех составляющих
    height = (
        tilt
        + offset
        + spherical
        + astig
        + coma
        + central_defect
        + roughness
        + waviness
        + scratches
        + pits
    )

    return height


# ------------------------------------------------------------
# 6. РАСЧЁТ ИНТЕРФЕРЕНЦИИ
# ------------------------------------------------------------

def calculate_interference(p):
    """Возвращает эталон, OPD, фазу и интенсивность интерферограммы."""
    reference = reference_surface()
    test = test_surface(p)

    # Отражённый свет: OPD = 2 * разность высот
    opd = 2 * (test - reference)
    phase = 2 * np.pi * opd / WAVELENGTH

    E_reference = np.ones_like(X, dtype=complex)
    E_test = np.exp(1j * phase)

    intensity = np.abs(E_reference + E_test)**2 / 4

    return reference, opd, phase, intensity


# ------------------------------------------------------------
# 7. СОХРАНЕНИЕ ИЗОБРАЖЕНИЙ
# ------------------------------------------------------------

def save_surface_3d(data, title, cmap, filepath):
    """Сохраняет 3D-график поверхности (OPD в нм)."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)

    data_masked = np.where(APERTURE, data, np.nan)

    fig = plt.figure(figsize=(8, 6), facecolor="white")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(
        Xs, Ys,
        data_masked[::PLOT_STEP, ::PLOT_STEP] * 1e9,
        cmap=cmap,
        edgecolor="none"
    )
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("OPD (nm)")

    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_map(data, title, cmap, filepath, label, vmin=None, vmax=None):
    """Сохраняет двумерную карту с цветовой шкалой."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        data,
        extent=EXTENT,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal"
    )
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    fig.colorbar(im, ax=ax, label=label)

    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_text(text, filepath):
    """Сохраняет текстовый отчёт, создавая папку при необходимости."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    filepath.write_text(text, encoding="utf-8")


# ------------------------------------------------------------
# 8. ВЫЧИСЛЕНИЕ СТАТИСТИКИ
# ------------------------------------------------------------

def compute_statistics(opd, phase):
    """Возвращает OPD PV, OPD RMS и PHASE PV по апертуре."""
    opd_values = opd[APERTURE]
    opd_pv = np.max(opd_values) - np.min(opd_values)
    opd_rms = np.sqrt(np.mean((opd_values - np.mean(opd_values))**2))
    phase_pv = np.max(phase[APERTURE]) - np.min(phase[APERTURE])

    return {
        "opd_pv_nm": opd_pv * 1e9,
        "opd_rms_nm": opd_rms * 1e9,
        "phase_pv_waves": phase_pv / (2 * np.pi),
    }


# ------------------------------------------------------------
# 9. ГЛАВНЫЙ ПАЙПЛАЙН
# ------------------------------------------------------------

def pipeline(piston_value):

    params = PARAMS.copy()
    params["piston"] = piston_value

    reference, opd, phase, intensity = calculate_interference(params)
    stats = compute_statistics(opd, phase)

    name = f"{piston_value}.png"

    save_surface_3d(
        reference, "Reference wavefront", "winter",
        OUTPUT_DIR / SUBDIRS["reference"] / name
    )
    save_surface_3d(
        opd, "Test wavefront (OPD)", "plasma",
        OUTPUT_DIR / SUBDIRS["test"] / name
    )
    save_map(
        np.where(APERTURE, phase, np.nan),
        "Phase difference", "twilight",
        OUTPUT_DIR / SUBDIRS["phase"] / name,
        "Phase (rad)"
    )
    save_map(
        np.where(APERTURE, intensity, np.nan),
        "Interferogram", "gray",
        OUTPUT_DIR / SUBDIRS["interferogram"] / name,
        "Intensity", vmin=0, vmax=1
    )

    report = (
        f"Piston: {piston_value} nm\n"
        f"OPD PV: {stats['opd_pv_nm']:.2f} nm\n"
        f"OPD RMS: {stats['opd_rms_nm']:.2f} nm\n"
        f"PHASE PV: {stats['phase_pv_waves']:.2f} waves\n"
    )
    print(report)
    save_text(report, OUTPUT_DIR / SUBDIRS["statistics"] / f"{piston_value}.txt")


def main():

    create_output_folders()

    for piston_value in PISTON_VALUES:
        pipeline(piston_value)

    print(f"Все результаты сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
