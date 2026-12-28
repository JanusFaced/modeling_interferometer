import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from skimage.restoration import unwrap_phase
from scipy.ndimage import gaussian_filter
from pathlib import Path

matplotlib.use("Agg")

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SUBDIRS = {
    "reference": "01_reference",
    "test": "02_test",
    "frames": "04_interferogram",
    "statistics": "05_statistics",
    "reconstructed": "06_reconstructed",
    "zernike": "06b_zernike",
    "difference": "07_difference",
    "comparison": "08_comparison",
}

WAVELENGTH = 632.8e-9
N = 480
PLOT_STEP = 1
RANDOM_SEED = 42

DIAMETER = 0.100

PARAMS = {
    "piston": 0.0,
    "tilt_x": 0.0,
    "tilt_y": 0.0,
    "power": 0.01,
    "astigmatism": 0.05,
    "coma": 0.01,
    "defect": 0.0,
    "roughness": 0.10,
    "roughness_scale": 0.30,
    "waviness": 0.0,
    "waviness_frequency": 0.0,
    "scratch_depth": 0.0,
    "scratch_angle": 0.0,
    "pits_depth": 0.0,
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

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def create_output_folders():
    ensure_dir(OUTPUT_DIR)
    for subdir in SUBDIRS.values():
        ensure_dir(OUTPUT_DIR / subdir)

def save_image(data, title, filename, cmap="gray", label="", vmin=None, vmax=None):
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
    return np.where(APERTURE, intensity, 0.0)

def estimate_carrier_and_bandwidth(
        frame,
        aperture,
        dc_exclusion_px=3.0,
        smooth_sigma=1.0,
        energy_fraction=0.95,
        max_bandwidth_px=None,
    ):

    frame = np.asarray(frame, dtype=float)
    aperture = np.asarray(aperture, dtype=bool)

    if frame.shape != aperture.shape:
        raise ValueError("frame и aperture должны иметь одинаковую форму.")

    frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

    if not aperture.any():
        raise ValueError("Апертура пуста.")

    centered = np.zeros_like(frame)
    centered[aperture] = frame[aperture] - frame[aperture].mean()

    spectrum = np.fft.fftshift(np.fft.fft2(centered))
    magnitude = np.abs(spectrum)

    h, w = frame.shape
    fx = np.fft.fftshift(np.fft.fftfreq(w) * w)
    fy = np.fft.fftshift(np.fft.fftfreq(h) * h)
    FX, FY = np.meshgrid(fx, fy)

    search_image = gaussian_filter(magnitude, sigma=smooth_sigma)

    outside_dc = FX**2 + FY**2 > dc_exclusion_px**2
    search_image[~outside_dc] = 0

    peak_y, peak_x = np.unravel_index(np.argmax(search_image), search_image.shape)
    kx = float(fx[peak_x])
    ky = float(fy[peak_y])

    distance_to_dc = np.hypot(kx, ky)
    limit = min(distance_to_dc * 0.45, min(h, w) * 0.25)

    if max_bandwidth_px is not None:
        limit = min(limit, float(max_bandwidth_px))

    if limit <= 0:
        raise ValueError("Не удалось определить допустимый радиус полосы.")

    radius = np.hypot(FX - kx, FY - ky)
    inside = radius <= limit

    r = radius[inside]
    power = magnitude[inside] ** 2

    bins = np.arange(0, int(np.ceil(limit)) + 2)
    radial_power, edges = np.histogram(r, bins=bins, weights=power)
    cumulative = np.cumsum(radial_power)

    if cumulative[-1] <= 0:
        raise ValueError("В найденной области нет спектральной энергии.")

    target = energy_fraction * cumulative[-1]
    index = np.searchsorted(cumulative, target)
    bandwidth_px = float(max(1.0, edges[min(index + 1, len(edges) - 1)]))

    return (kx, ky), bandwidth_px

def reconstruct_ftt(frame, carrier_px, bandwidth_px, calculation_name):

    ensure_dir(OUTPUT_DIR / "05_statistics" / calculation_name)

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

    frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

    mean_inside = frame[APERTURE].mean()
    centered = np.zeros_like(frame)
    centered[APERTURE] = frame[APERTURE] - mean_inside

    save_image(
        frame,
        "0. Исходный кадр",
        f"{calculation_name}/s0_frame",
        label="Интенсивность"
    )
    
    save_image(
        np.where(APERTURE, centered, np.nan),
        "1. Кадр без среднего внутри апертуры",
        f"{calculation_name}/s1_centered",
        label="I - mean",
    )

    F = np.fft.fftshift(np.fft.fft2(centered))
    spectrum = np.log10(np.abs(F) + 1e-12)

    save_image(
        spectrum,
        f"2. Спектр log10|F|, несущая около ({kx:g}, {ky:g})",
        f"{calculation_name}/s2_spectrum",
        cmap="magma",
        label="log10|F|",
    )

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
        f"{calculation_name}/s3_mask",
        cmap="gray",
        label="0/1",
    )

    filtered_spectrum = F * sideband_mask
    save_image(
        np.log10(np.abs(filtered_spectrum) + 1e-12),
        "3b. Спектр после выделения боковой полосы",
        f"{calculation_name}/s3b_masked_spectrum",
        cmap="magma",
        label="log10|F|",
    )

    analytic = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))

    save_image(
        np.where(APERTURE, np.abs(analytic), np.nan),
        "4. Амплитуда выделенной компоненты",
        f"{calculation_name}/s4_amplitude",
        label="|analytic|",
    )

    phase_raw = np.angle(analytic)
    save_image(
        np.where(APERTURE, phase_raw, np.nan),
        "5. Фаза с несущей",
        f"{calculation_name}/s5_phase_raw",
        cmap="twilight",
        label="рад",
        vmin=-np.pi,
        vmax=np.pi,
    )

    yy, xx = np.indices((h, w))
    carrier_map = 2 * np.pi * (kx * xx / w + ky * yy / h)
    wrapped = np.angle(np.exp(1j * (phase_raw - carrier_map)))

    save_image(
        np.where(APERTURE, wrapped, np.nan),
        "6. Фаза поверхности (обёрнутая)",
        f"{calculation_name}/s6b_wrapped",
        cmap="twilight",
        label="рад",
        vmin=-np.pi,
        vmax=np.pi,
    )

    phase_masked = np.ma.array(wrapped, mask=~APERTURE)
    unwrapped = unwrap_phase(phase_masked).filled(np.nan)

    save_image(
        unwrapped,
        "7. Развёрнутая фаза",
        f"{calculation_name}/s7_unwrapped",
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
        f"{calculation_name}/s8_profile",
    )

    rec_opd = unwrapped * WAVELENGTH / (2 * np.pi)
    return rec_opd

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

def zernike_nm(n, m, rho, theta):

    if n < 0 or abs(m) > n or (n - abs(m)) % 2:
        raise ValueError("Недопустимая пара индексов (n, m).")

    ma = abs(m)
    radial = np.zeros_like(rho, dtype=float)

    for s in range((n - ma) // 2 + 1):
        coeff = (
            (-1) ** s
            * math.factorial(n - s)
            / (
                math.factorial(s)
                * math.factorial((n + ma) // 2 - s)
                * math.factorial((n - ma) // 2 - s)
            )
        )
        radial += coeff * rho ** (n - 2 * s)

    if m == 0:
        norm = math.sqrt(n + 1)
        angular = np.ones_like(theta)
    elif m > 0:
        norm = math.sqrt(2 * (n + 1))
        angular = np.cos(m * theta)
    else:
        norm = math.sqrt(2 * (n + 1))
        angular = np.sin(ma * theta)

    return norm * radial * angular

def fit_zernike(surface, aperture, modes):

    surface = np.asarray(surface, dtype=float)
    aperture = np.asarray(aperture, dtype=bool)

    if surface.shape != aperture.shape:
        raise ValueError("surface и aperture должны иметь одинаковую форму.")

    h, w = surface.shape
    yy, xx = np.indices((h, w))
    iy, ix = np.nonzero(aperture)

    if len(ix) == 0:
        raise ValueError("Апертура пуста.")

    cx, cy = ix.mean(), iy.mean()
    radius = np.sqrt((ix - cx) ** 2 + (iy - cy) ** 2).max()

    x = (xx - cx) / radius
    y = (cy - yy) / radius
    rho = np.hypot(x, y)
    theta = np.arctan2(y, x)

    valid = aperture & (rho <= 1.0) & np.isfinite(surface)

    A = np.column_stack([
        zernike_nm(n, m, rho[valid], theta[valid])
        for n, m in modes
    ])
    values = surface[valid]

    coeffs, *_ = np.linalg.lstsq(A, values, rcond=None)

    reconstructed = np.full_like(surface, np.nan, dtype=float)
    reconstructed[valid] = A @ coeffs

    return dict(zip(modes, coeffs)), reconstructed

def pipeline():

    norm_surface = PARAMS.copy()
    tilt_surface = PARAMS.copy()
    
    reference = np.zeros_like(X)
    norm_test_surface = make_test_surface(norm_surface)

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

    combi = [
        (0, 3),
        (0, -3),
        (3, 0),
        (-3, 0),
        (2.5, 2.5),
        (-2.5, -2.5),
        (2.5, -2.5),
        (-2.5, 2.5),        
    ]

    for tilt_puck in combi:

        tilt_x, tilt_y = tilt_puck[0], tilt_puck[1]

        print(f" ______ Замеры с наклонами по X = {tilt_x} и по Y = {tilt_y} ______")

        tilt_surface["tilt_x"] = tilt_x
        tilt_surface["tilt_y"] = tilt_y

        tilt_test_surface = make_test_surface(tilt_surface)

        intensity = imitation_fizo(reference, tilt_test_surface)

        save_map(
            np.where(APERTURE, intensity, np.nan),
            "Fizeau frame with carrier",
            "gray",
            OUTPUT_DIR / SUBDIRS["frames"] / f"0_x{tilt_x}_y{tilt_y}.png",
            "Intensity",
            vmin=0,
            vmax=1,
        )

        CARRIER_PX, BANDWIDTH_PX = estimate_carrier_and_bandwidth(intensity, APERTURE)

        print("CARRIER_PX = ", CARRIER_PX, " | BANDWIDTH_PX = ", BANDWIDTH_PX)

        rec_opd = reconstruct_ftt(
            intensity,
            carrier_px=CARRIER_PX,
            bandwidth_px=BANDWIDTH_PX,
            calculation_name=f"x{tilt_x}_y{tilt_y}",
        )

        save_surface_3d(
            rec_opd,
            "Reconstructed OPD",
            "plasma",
            OUTPUT_DIR / SUBDIRS["reconstructed"] / f"0_x{tilt_x}_y{tilt_y}.png",
        )

        metrics, diff = compare_surfaces(norm_test_surface, rec_opd)

        save_map(
            np.where(APERTURE, diff * 1e9, np.nan),
            "Reconstruction error (rec - true)",
            "RdBu_r",
            OUTPUT_DIR / SUBDIRS["difference"] / f"0_x{tilt_x}_y{tilt_y}.png",
            "OPD error (nm)",
        )

        modes = [
            (0, 0),
            (1, -1), (1, 1),
            (2, -2), (2, 0), (2, 2),
        ]

        coeffs, fitted = fit_zernike(rec_opd, APERTURE, modes)

        for mode, value in coeffs.items():
            print(f"Z{mode}: {value} nm")

        save_surface_3d(
            fitted,
            "Fitted zernike",
            "plasma",
            OUTPUT_DIR / SUBDIRS["zernike"] / f"0_x{tilt_x}_y{tilt_y}.png",
        )

        report = (
            "\nСравнение синтетической поверхности с восстановленной\n"
            f"rms у синтетической = {metrics['rms_true_nm']} nm\n"
            f"rms у восстановленной = {metrics['rms_rec_nm']} nm\n"
            f"rms у разницы = {metrics['rms_diff_nm']} nm\n"
            f"pv у разницы = {metrics['pv_diff_nm']} nm\n"
            f"error сравнения = {metrics['rel_error_percent']} %\n"
            f"correlation двух поверхностей друг с другом "
            f"= {metrics['correlation']}\n"
        )

        print(report)
        save_text(report, OUTPUT_DIR / SUBDIRS["comparison"] / f"0_x{tilt_x}_y{tilt_y}.txt")

def main():
    create_output_folders()
    pipeline()
    print(f"Все результаты сохранены в: {OUTPUT_DIR}")

main()


