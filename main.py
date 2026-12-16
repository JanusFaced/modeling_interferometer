import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.restoration import unwrap_phase


# ---------------------------------------------------------------------
# Настройки и сетка
# ---------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SUBDIRS = {
    "reference": "01_reference",
    "test": "02_test",
    "frames": "04_interferogram",
    "statistics": "05_statistics",
    "reconstructed": "06_reconstructed",
    "difference": "07_difference",
    "comparison": "08_comparison",
}

WAVELENGTH = 632.8e-9       # длина волны, м
DIAMETER = 20e-3             # диаметр апертуры, м
N = 480                      # размер кадра N x N
PLOT_STEP = 1
RANDOM_SEED = 42

# При tilt_x = -6 поверхность создаёт около -12 периодов
# фазовой несущей по ширине всего кадра.
CARRIER_PX = (-12.0, 0.0)    # (kx, ky), в пикселях спектра
BANDWIDTH_PX = 5.0           # радиус боковой полосы в пикселях спектра

PARAMS = {
    "piston": 0.0,               # нм
    "tilt_x": 0.0,               # волны
    "tilt_y": 0.0,               # волны
    "power": 0.0,                # волны
    "astigmatism": 0.0,          # волны
    "coma": 0.0,                 # волны
    "defect": 0.0,               # нм
    "roughness": 1.20,           # RMS, нм
    "roughness_scale": 0.00,     # мм
    "waviness": 0.0,             # нм
    "waviness_frequency": 0.0,   # периодов по апертуре
    "scratch_depth": 0.0,        # нм
    "scratch_angle": 0.0,        # градусы
    "pits_depth": 0.0,           # нм
}

DEFECT_WIDTH = 0.12
SCRATCH_OFFSETS = [-0.32, 0.0, 0.32]
SCRATCH_WIDTH = 0.018
PIT_POSITIONS = [
    (-0.45, -0.30),
    (0.40, -0.35),
    (0.35, 0.40),
    (-0.35, 0.45),
    (0.0, -0.55),
    (0.55, 0.05),
]
PIT_WIDTH = 0.035

HALF_SIZE = DIAMETER / 2
x = np.linspace(-HALF_SIZE, HALF_SIZE, N)
y = np.linspace(-HALF_SIZE, HALF_SIZE, N)
X, Y = np.meshgrid(x, y)

Xn = X / HALF_SIZE
Yn = Y / HALF_SIZE
R = np.sqrt(Xn**2 + Yn**2)
APERTURE = R <= 1.0

X_MM = X * 1e3
Y_MM = Y * 1e3
Xs = X_MM[::PLOT_STEP, ::PLOT_STEP]
Ys = Y_MM[::PLOT_STEP, ::PLOT_STEP]
EXTENT = [
    -HALF_SIZE * 1e3, HALF_SIZE * 1e3,
    -HALF_SIZE * 1e3, HALF_SIZE * 1e3,
]

rng = np.random.default_rng(RANDOM_SEED)
RAW_NOISE = rng.normal(0, 1, (N, N))

fx = np.fft.fftfreq(N, d=x[1] - x[0])
fy = np.fft.fftfreq(N, d=y[1] - y[0])
FX, FY = np.meshgrid(fx, fy)
FREQUENCY_SQUARED = FX**2 + FY**2
RAW_SPECTRUM = np.fft.fft2(RAW_NOISE)


# ---------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_output_folders():
    ensure_dir(OUTPUT_DIR)
    for subdir in SUBDIRS.values():
        ensure_dir(OUTPUT_DIR / subdir)


def save_image(data, title, filename, cmap="gray", label="",
               vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        data,
        cmap=cmap,
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=label)
    fig.savefig(
        OUTPUT_DIR / SUBDIRS["statistics"] / f"{filename}.png",
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_surface_3d(data, title, cmap, filepath):
    filepath = Path(filepath)
    ensure_dir(filepath.parent)

    data_masked = np.where(APERTURE, data, np.nan)
    fig = plt.figure(figsize=(8, 6), facecolor="white")
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(
        Xs,
        Ys,
        data_masked[::PLOT_STEP, ::PLOT_STEP] * 1e9,
        cmap=cmap,
        edgecolor="none",
    )
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("OPD (nm)")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_map(data, title, cmap, filepath, label, vmin=None, vmax=None):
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
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    fig.colorbar(im, ax=ax, label=label)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_text(text, filepath):
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    filepath.write_text(text, encoding="utf-8")


def save_profile(curves, title, filename):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, values in curves.items():
        ax.plot(values, label=label)
    ax.set_title(title)
    ax.set_xlabel("Пиксель по X")
    ax.legend()
    fig.savefig(
        OUTPUT_DIR / SUBDIRS["statistics"] / f"{filename}.png",
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)


# ---------------------------------------------------------------------
# Поверхность и синтетическая интерферограмма
# ---------------------------------------------------------------------

def generate_roughness(amplitude_nm, correlation_mm):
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


def make_test_surface(p):
    tilt = (
        p["tilt_x"] * WAVELENGTH * Xn / 2
        + p["tilt_y"] * WAVELENGTH * Yn / 2
    )
    offset = np.full_like(X, p["piston"] * 1e-9)
    spherical = p["power"] * WAVELENGTH * R**2 / 2
    astig = p["astigmatism"] * WAVELENGTH / 2 * (Xn**2 - Yn**2)
    coma = p["coma"] * WAVELENGTH / 2 * Xn * (3 * R**2 - 2)
    central_defect = (
        p["defect"] * 1e-9 * np.exp(-(R / DEFECT_WIDTH)**2)
    )
    roughness = generate_roughness(
        p["roughness"],
        p["roughness_scale"],
    )
    waviness = (
        p["waviness"]
        * 1e-9
        * np.sin(2 * np.pi * p["waviness_frequency"] * (Xn + 0.35 * Yn))
    )

    angle = np.deg2rad(p["scratch_angle"])
    u = Xn * np.cos(angle) + Yn * np.sin(angle)
    v = -Xn * np.sin(angle) + Yn * np.cos(angle)

    scratch_shape = np.zeros_like(X)
    for position in SCRATCH_OFFSETS:
        transverse = np.exp(-((v - position) / SCRATCH_WIDTH)**2)
        longitudinal = np.exp(-(u / 0.85)**8)
        scratch_shape += transverse * longitudinal

    scratches = -p["scratch_depth"] * 1e-9 * scratch_shape

    pits = np.zeros_like(X)
    for px, py in PIT_POSITIONS:
        distance = (Xn - px)**2 + (Yn - py)**2
        pits += (
            -p["pits_depth"]
            * 1e-9
            * np.exp(-distance / (2 * PIT_WIDTH**2))
        )

    surface = (
        tilt + offset + spherical + astig + coma + central_defect
        + roughness + waviness + scratches + pits
    )
    return np.where(APERTURE, surface, 0.0)


def imitation_fizo(reference, test_surface):
    opd = 2 * (test_surface - reference)
    phase = 2 * np.pi * opd / WAVELENGTH
    intensity = np.abs(1 + np.exp(1j * phase))**2 / 4

    # Важно: для изображения вне апертуры используем ноль, не NaN.
    return np.where(APERTURE, intensity, 0.0)


# ---------------------------------------------------------------------
# Фурье-реконструкция круглого кадра
# ---------------------------------------------------------------------

def reconstruct_ftt(frame, carrier_px, bandwidth_px):
    frame = np.asarray(frame, dtype=float)

    if frame.shape != APERTURE.shape:
        raise ValueError(
            f"Размер frame {frame.shape} не совпадает с размером апертуры "
            f"{APERTURE.shape}."
        )

    if np.isscalar(carrier_px):
        kx, ky = float(carrier_px), 0.0
    else:
        kx, ky = map(float, carrier_px)

    h, w = frame.shape

    # На случай входного кадра с NaN/inf: заменяем их нулями.
    frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

    # Вычитание среднего только внутри круглой апертуры.
    mean_inside = frame[APERTURE].mean()
    centered = np.zeros_like(frame)
    centered[APERTURE] = frame[APERTURE] - mean_inside

    save_image(frame, "0. Исходный кадр", "s0_frame", label="Интенсивность")
    save_image(
        np.where(APERTURE, centered, np.nan),
        "1. Кадр без среднего внутри апертуры",
        "s1_centered",
        label="I - mean",
    )

    # Окно уменьшающего краевые артефакты не применяем:
    # для круглой апертуры достаточно занулять область вне неё.
    F = np.fft.fftshift(np.fft.fft2(centered))
    spectrum = np.log10(np.abs(F) + 1e-12)

    save_image(
        spectrum,
        f"2. Спектр log10|F|, несущая около ({kx:g}, {ky:g})",
        "s2_spectrum",
        cmap="magma",
        label="log10|F|",
    )

    # Координаты здесь — в пикселях сдвинутого спектра.
    fx_shifted = np.fft.fftshift(np.fft.fftfreq(w) * w)
    fy_shifted = np.fft.fftshift(np.fft.fftfreq(h) * h)
    FX_shifted, FY_shifted = np.meshgrid(fx_shifted, fy_shifted)

    bandwidth_px = float(bandwidth_px)
    if bandwidth_px <= 0:
        raise ValueError("bandwidth_px должен быть положительным.")

    sideband_mask = (
        (FX_shifted - kx)**2 + (FY_shifted - ky)**2
        <= bandwidth_px**2
    )

    save_image(
        sideband_mask.astype(float),
        "3. Круглая маска боковой полосы",
        "s3_mask",
        cmap="gray",
        label="0/1",
    )

    filtered_spectrum = F * sideband_mask
    save_image(
        np.log10(np.abs(filtered_spectrum) + 1e-12),
        "3b. Спектр после выделения боковой полосы",
        "s3b_masked_spectrum",
        cmap="magma",
        label="log10|F|",
    )

    # Восстановление комплексного поля.
    analytic = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))

    save_image(
        np.where(APERTURE, np.abs(analytic), np.nan),
        "4. Амплитуда выделенной компоненты",
        "s4_amplitude",
        label="|analytic|",
    )

    phase_raw = np.angle(analytic)
    save_image(
        np.where(APERTURE, phase_raw, np.nan),
        "5. Фаза с несущей",
        "s5_phase_raw",
        cmap="twilight",
        label="рад",
        vmin=-np.pi,
        vmax=np.pi,
    )

    # Убираем известный наклон несущей.
    yy, xx = np.indices((h, w))
    carrier_map = 2 * np.pi * (kx * xx / w + ky * yy / h)
    wrapped = np.angle(np.exp(1j * (phase_raw - carrier_map)))

    save_image(
        np.where(APERTURE, wrapped, np.nan),
        "6. Фаза поверхности (обёрнутая)",
        "s6b_wrapped",
        cmap="twilight",
        label="рад",
        vmin=-np.pi,
        vmax=np.pi,
    )

    # Разворачиваем только внутри апертуры.
    # Маска не даёт алгоритму считать область вне круглой апертуры данными.
    phase_masked = np.ma.array(wrapped, mask=~APERTURE)
    unwrapped = unwrap_phase(phase_masked).filled(np.nan)

    save_image(
        unwrapped,
        "7. Развёрнутая фаза",
        "s7_unwrapped",
        label="рад",
    )

    mid = h // 2
    save_profile(
        {
            "несущая": carrier_map[mid],
            "фаза с несущей": np.unwrap(phase_raw[mid]),
            "фаза поверхности": unwrapped[mid],
        },
        "Профиль центральной строки",
        "s8_profile",
    )

    # Из фазы получаем OPD. Для отражательной поверхности высота
    # будет OPD / 2, если именно высота, а не OPD нужна на выходе.
    rec_opd = unwrapped * WAVELENGTH / (2 * np.pi)
    return rec_opd


# ---------------------------------------------------------------------
# Сравнение и запуск
# ---------------------------------------------------------------------

def compare_surfaces(true_opd, rec_opd):
    true_c = true_opd - np.mean(true_opd[APERTURE])
    rec_c = rec_opd - np.mean(rec_opd[APERTURE])
    diff = rec_c - true_c

    true_vals = true_c[APERTURE]
    rec_vals = rec_c[APERTURE]
    diff_vals = diff[APERTURE]

    rms_true = np.sqrt(np.mean(true_vals**2))
    rms_rec = np.sqrt(np.mean(rec_vals**2))
    rms_diff = np.sqrt(np.mean(diff_vals**2))

    metrics = {
        "rms_true_nm": rms_true * 1e9,
        "rms_rec_nm": rms_rec * 1e9,
        "rms_diff_nm": rms_diff * 1e9,
        "pv_diff_nm": (np.max(diff_vals) - np.min(diff_vals)) * 1e9,
        "rel_error_percent": (
            100 * rms_diff / rms_true if rms_true > 0 else np.nan
        ),
        "correlation": np.corrcoef(true_vals, rec_vals)[0, 1],
    }
    return metrics, diff


def pipeline():
    reference = np.zeros_like(X)

    norm_surface = PARAMS.copy()
    norm_surface["tilt_x"] = 0.0
    norm_surface["tilt_y"] = 0.0

    tilt_surface = PARAMS.copy()
    tilt_surface["tilt_x"] = -6.0
    tilt_surface["tilt_y"] = 0.0

    norm_test_surface = make_test_surface(norm_surface)
    tilt_test_surface = make_test_surface(tilt_surface)

    intensity = imitation_fizo(reference, tilt_test_surface)

    save_surface_3d(
        reference,
        "Reference wavefront",
        "winter",
        OUTPUT_DIR / SUBDIRS["reference"] / "0.png",
    )
    save_surface_3d(
        norm_test_surface,
        "Test wavefront (OPD)",
        "plasma",
        OUTPUT_DIR / SUBDIRS["test"] / "0.png",
    )
    save_map(
        np.where(APERTURE, intensity, np.nan),
        "Fizeau frame with carrier",
        "gray",
        OUTPUT_DIR / SUBDIRS["frames"] / "0_ftt.png",
        "Intensity",
        vmin=0,
        vmax=1,
    )

    rec_opd = reconstruct_ftt(
        intensity,
        carrier_px=CARRIER_PX,
        bandwidth_px=BANDWIDTH_PX,
    )

    save_surface_3d(
        rec_opd,
        "Reconstructed OPD",
        "plasma",
        OUTPUT_DIR / SUBDIRS["reconstructed"] / "0.png",
    )

    metrics, diff = compare_surfaces(norm_test_surface, rec_opd)

    save_map(
        np.where(APERTURE, diff * 1e9, np.nan),
        "Reconstruction error (rec - true)",
        "RdBu_r",
        OUTPUT_DIR / SUBDIRS["difference"] / "0.png",
        "OPD error (nm)",
    )

    report = (
        "\n--- Сравнение синтетической поверхности "
        "с восстановленной ---\n"
        f"rms у синтетической = {metrics['rms_true_nm']} nm\n"
        f"rms у восстановленной = {metrics['rms_rec_nm']} nm\n"
        f"rms у разницы = {metrics['rms_diff_nm']} nm\n"
        f"pv у разницы = {metrics['pv_diff_nm']} nm\n"
        f"error сравнения = {metrics['rel_error_percent']} %\n"
        f"correlation двух поверхностей друг с другом "
        f"= {metrics['correlation']}\n"
    )

    print(report)
    save_text(report, OUTPUT_DIR / SUBDIRS["comparison"] / "0.txt")


def main():
    create_output_folders()
    pipeline()
    print(f"Все результаты сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()


