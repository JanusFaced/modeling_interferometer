import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

matplotlib.use("Agg")
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SUBDIRS = {
    "reference": "01_reference",
    "test": "02_test",
    "frames": "04_interferogram",
    "comparison": "05_statistics",
    "reconstructed": "06_reconstructed",
    "difference": "07_difference",
}

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def create_output_folders():
    ensure_dir(OUTPUT_DIR)
    for subdir in SUBDIRS.values():
        ensure_dir(OUTPUT_DIR / subdir)

WAVELENGTH = 632.8e-9 # Длина волны, м
DIAMETER = 20e-3 # Диаметр апертуры, м
N = 480 # Размер сетки N x N
PLOT_STEP = 4 # Прореживание сетки для 3D-графиков
RANDOM_SEED = 42 # Сид для воспроизводимости шероховатости

# Параметры тестовой поверхности
PARAMS = {
    "piston": 0.0, # Смещение, нм
    "tilt_x": -3.00, # Наклон по X, волны
    "tilt_y": 0.00, # Наклон по Y, волны
    "power": 0.00, # Сферическая ошибка, волны
    "astigmatism": 0.00, # Астигматизм, волны
    "coma": 0.00, # Кома, волны
    "defect": 0.00, # Центральный дефект, нм
    "roughness": 0.00, # Шероховатость RMS, нм
    "roughness_scale": 0.25, # Масштаб шероховатости, мм
    "waviness": 0.0, # Волнистость, нм
    "waviness_frequency": 5.0, # Число периодов по апертуре
    "scratch_depth": 0.0, # Глубина царапин, нм
    "scratch_angle": 30.0, # Угол царапин, градусы
    "pits_depth": 0.0, # Глубина питтингов, нм
}

#PSI
PHASE_SHIFTS = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]

DEFECT_WIDTH = 0.12 # Ширина центрального дефекта (норм.)
SCRATCH_OFFSETS = [-0.32, 0.0, 0.32] # Положения царапин (норм.)
SCRATCH_WIDTH = 0.018 # Ширина царапины (норм.)
PIT_POSITIONS = [
    (-0.45, -0.30),
    (0.40, -0.35),
    (0.35, 0.40),
    (-0.35, 0.45),
    (0.0, -0.55),
    (0.55, 0.05),
]
PIT_WIDTH = 0.035 # Ширина питтинга (норм.)

HALF_SIZE = DIAMETER / 2

x = np.linspace(-HALF_SIZE, HALF_SIZE, N)
y = np.linspace(-HALF_SIZE, HALF_SIZE, N)
X, Y = np.meshgrid(x, y)

Xn = X / HALF_SIZE # Нормированные координаты [-1, 1]
Yn = Y / HALF_SIZE
R = np.sqrt(Xn**2 + Yn**2)

APERTURE = R <= 1.0

X_MM = X * 1e3
Y_MM = Y * 1e3
Xs = X_MM[::PLOT_STEP, ::PLOT_STEP]
Ys = Y_MM[::PLOT_STEP, ::PLOT_STEP]
EXTENT = [-HALF_SIZE * 1e3, HALF_SIZE * 1e3, -HALF_SIZE * 1e3, HALF_SIZE * 1e3]

rng = np.random.default_rng(RANDOM_SEED)
RAW_NOISE = rng.normal(0, 1, (N, N))

fx = np.fft.fftfreq(N, d=x[1] - x[0])
fy = np.fft.fftfreq(N, d=y[1] - y[0])
FX, FY = np.meshgrid(fx, fy)
FREQUENCY_SQUARED = FX**2 + FY**2
RAW_SPECTRUM = np.fft.fft2(RAW_NOISE)

def generate_roughness(amplitude_nm, correlation_mm):
    correlation_m = correlation_mm * 1e-3
    filter_mask = np.exp(-2 * np.pi**2 * correlation_m**2 * FREQUENCY_SQUARED)
    filtered = np.fft.ifft2(RAW_SPECTRUM * filter_mask).real
    values = filtered[APERTURE]
    rms = np.sqrt(np.mean(values**2))
    if rms > 0:
        filtered /= rms

    return amplitude_nm * 1e-9 * filtered

def make_test_surface(p):

    tilt = p["tilt_x"] * WAVELENGTH * Xn / 2 + p["tilt_y"] * WAVELENGTH * Yn / 2
    offset = np.full_like(X, p["piston"] * 1e-9)
    spherical = p["power"] * WAVELENGTH * R**2 / 2
    astig = p["astigmatism"] * WAVELENGTH / 2 * (Xn**2 - Yn**2)
    coma = p["coma"] * WAVELENGTH / 2 * Xn * (3 * R**2 - 2)
    central_defect = p["defect"] * 1e-9 * np.exp(-(R / DEFECT_WIDTH)**2)
    roughness = generate_roughness(p["roughness"], p["roughness_scale"])
    waviness = p["waviness"]*1e-9*np.sin(2*np.pi*p["waviness_frequency"]*(Xn + 0.35*Yn))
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
        pits += -p["pits_depth"] * 1e-9 * np.exp(-distance / (2 * PIT_WIDTH**2))

    return tilt+offset+spherical+astig+coma+central_defect+roughness+waviness+scratches+pits

def calculate_interference(reference, test_surface, carrier_px):
    opd = 2 * (test_surface - reference)
    phase = 2 * np.pi * opd / WAVELENGTH
    carrier = 2 * np.pi * carrier_px * np.arange(N) / N
    E_reference = np.exp(-1j * carrier)[None, :] * np.ones_like(X, dtype=complex)
    E_test = np.exp(1j * phase)
    intensity = np.abs(E_reference + E_test)**2 / 4
    return opd, phase, intensity

def save_surface_3d(data, title, cmap, filepath):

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
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    filepath.write_text(text, encoding="utf-8")

def compute_statistics(opd, phase):
    opd_values = opd[APERTURE]
    opd_pv = np.max(opd_values) - np.min(opd_values)
    opd_rms = np.sqrt(np.mean((opd_values - np.mean(opd_values))**2))
    phase_pv = np.max(phase[APERTURE]) - np.min(phase[APERTURE])

    return {
        "opd_pv_nm": opd_pv * 1e9,
        "opd_rms_nm": opd_rms * 1e9,
        "phase_pv_waves": phase_pv / (2 * np.pi),
    }

def generate_phase_shifted_frames(opd):
    phase = 2 * np.pi * opd / WAVELENGTH
    frames = [0.5 * (1 + np.cos(phase + delta)) for delta in PHASE_SHIFTS]
    return frames

def reconstruct_phase(frames):
    I0, I1, I2, I3 = frames
    wrapped = np.arctan2(I3 - I1, I0 - I2)
    unwrapped = np.unwrap(np.unwrap(wrapped, axis=1), axis=0)
    return wrapped, unwrapped

def compare_surfaces(true_opd, rec_opd):
    true_c = true_opd - np.mean(true_opd[APERTURE])
    rec_c = rec_opd - np.mean(rec_opd[APERTURE])

    diff = rec_c - true_c

    true_vals = true_c[APERTURE]
    rec_vals = rec_c[APERTURE]
    diff_vals = diff[APERTURE]

    rms_true = np.sqrt(np.mean(true_vals**2))
    rms_diff = np.sqrt(np.mean(diff_vals**2))
    pv_diff = np.max(diff_vals) - np.min(diff_vals)
    correlation = np.corrcoef(true_vals, rec_vals)[0, 1]

    metrics = {
        "rms_true_nm": rms_true * 1e9,
        "rms_rec_nm": np.sqrt(np.mean(rec_vals**2)) * 1e9,
        "rms_diff_nm": rms_diff * 1e9,
        "pv_diff_nm": pv_diff * 1e9,
        "rel_error_percent": 100 * rms_diff / rms_true if rms_true > 0 else np.nan,
        "correlation": correlation,
    }

    return metrics, rec_c, diff

def reconstruct_ftt(frame, carrier_px):
    frame = frame - frame.mean()
    h, w = frame.shape
    F = np.fft.fft2(frame)
    fx = np.fft.fftfreq(w) * w
    fy = np.fft.fftfreq(h) * h
    FX, FY = np.meshgrid(fx, fy)
    k = carrier_px
    mask = (np.abs(FX - k) < k / 2) & (np.abs(FY) < k / 2)
    analytic = np.fft.ifft2(F * mask)
    carrier = 2 * np.pi * k * np.arange(w) / w
    wrapped = np.angle(np.exp(1j * (np.angle(analytic) - carrier[None, :])))
    unwrapped = np.unwrap(np.unwrap(wrapped, axis=1), axis=0)
    return wrapped, unwrapped

def pipeline():

    mode_work = "FTT" #PSI, FTT

    reference = np.zeros_like(X)
    test_surface = make_test_surface(PARAMS)

    opd, phase, intensity = calculate_interference(reference, test_surface, 0)
    stats = compute_statistics(opd, phase)

    name = f"0.png"

    save_surface_3d(
        reference, "Reference wavefront", "winter",
        OUTPUT_DIR / SUBDIRS["reference"] / name
    )
    save_surface_3d(
        test_surface, "Test wavefront (OPD)", "plasma",
        OUTPUT_DIR / SUBDIRS["test"] / name
    )

    if mode_work == "PSI":
        frames = generate_phase_shifted_frames(opd)

        for k, frame in enumerate(frames):
            save_map(
                np.where(APERTURE, frame, np.nan),
                f"Phase-shifted frame {k} (delta = {PHASE_SHIFTS[k]:.2f} rad)",
                "gray",
                OUTPUT_DIR / SUBDIRS["frames"] / f"0_step{k}.png",
                "Intensity", vmin=0, vmax=1
            )

        wrapped, unwrapped = reconstruct_phase(frames)

    elif mode_work == "FTT":

        save_map(
            np.where(APERTURE, intensity, np.nan),
            "Fizeau frame with carrier", "gray",
            OUTPUT_DIR / SUBDIRS["frames"] / "0_ftt.png",
            "Intensity", vmin=0, vmax=1
        )

        CARRIER_PX = 14

        wrapped, unwrapped = reconstruct_ftt(intensity, CARRIER_PX)

    rec_opd = unwrapped * WAVELENGTH / (2 * np.pi)
    metrics, rec_c, diff = compare_surfaces(opd, rec_opd)

    save_surface_3d(
        rec_c, "Reconstructed OPD", "plasma",
        OUTPUT_DIR / SUBDIRS["reconstructed"] / name
    )
    save_map(
        np.where(APERTURE, diff * 1e9, np.nan),
        "Reconstruction error (rec - true)", "RdBu_r",
        OUTPUT_DIR / SUBDIRS["difference"] / name,
        "OPD error (nm)"
    )

    report = (
        f"Piston: 0 nm\n"
        f"OPD PV: {stats['opd_pv_nm']:.2f} nm\n"
        f"OPD RMS: {stats['opd_rms_nm']:.2f} nm\n"
        f"PHASE PV: {stats['phase_pv_waves']:.2f} waves\n"
        f"\n--- Сравнение с восстановленной поверхностью ---\n"
        f"RMS исходной (без piston): {metrics['rms_true_nm']:.3f} nm\n"
        f"RMS восстановленной: {metrics['rms_rec_nm']:.3f} nm\n"
        f"RMS ошибки: {metrics['rms_diff_nm']:.3f} nm\n"
        f"PV ошибки: {metrics['pv_diff_nm']:.3f} nm\n"
        f"Относительная ошибка: {metrics['rel_error_percent']:.2f} %\n"
        f"Корреляция: {metrics['correlation']:.6f}\n"
    )
    print(report)
    save_text(report, OUTPUT_DIR / SUBDIRS["comparison"] / f"0.txt")

def main():
    create_output_folders()
    pipeline()
    print(f"Все результаты сохранены в: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

