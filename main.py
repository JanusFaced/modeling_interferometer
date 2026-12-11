
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# NEWTON RINGS SIMULATOR
# Interactive optical interference simulation
# ============================================================

# ---------- Initial parameters ----------

N = 650
FIELD = 4.0e-3       # Simulation field, meters

R0 = 1.0             # Lens radius of curvature, m
LAMBDA0 = 550e-9     # Wavelength, m
GAP0 = 0.0           # Initial air gap, m
N_MEDIUM0 = 1.0      # Refractive index
VISIBILITY0 = 1.0    # Fringe visibility

# ---------- Coordinate grid ----------

x = np.linspace(-FIELD, FIELD, N)
y = np.linspace(-FIELD, FIELD, N)

X, Y = np.meshgrid(x, y)
RR = np.sqrt(X**2 + Y**2)

R_MM = RR * 1e3

# ---------- Color map ----------

colors = [
    "#050510",
    "#10104a",
    "#164f9b",
    "#00a6a6",
    "#7cce78",
    "#f5d65e",
    "#ed7738",
    "#e7e7ef"
]

cmap = LinearSegmentedColormap.from_list(
    "newton",
    colors,
    N=256
)

# ---------- Physics ----------

def calculate_intensity(R, wavelength, gap, n, visibility):

    # Thin-film thickness
    thickness = gap + RR**2 / (2 * R)

    # Optical phase difference
    phase = 4 * np.pi * n * thickness / wavelength

    # Reflected-light intensity
    intensity = 0.5 * (
        1 - visibility * np.cos(phase)
    )

    return intensity, thickness


# ---------- Initial calculation ----------

intensity, thickness = calculate_intensity(
    R0, LAMBDA0, GAP0, N_MEDIUM0, VISIBILITY0
)

# ---------- Figure ----------

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(15, 9),
    facecolor="#10121b"
)

fig.canvas.manager.set_window_title(
    "Newton Rings Simulator"
)

fig.suptitle(
    "NEWTON RINGS SIMULATOR",
    fontsize=20,
    fontweight="bold",
    color="#e5e9ff",
    y=0.96
)

fig.text(
    0.5, 0.925,
    "Thin-film interference | Optical simulation",
    ha="center",
    color="#8c9bb8",
    fontsize=10
)

# ---------- Main interference image ----------

ax_img = fig.add_axes([0.055, 0.32, 0.48, 0.55])

im = ax_img.imshow(
    intensity,
    extent=[
        -FIELD*1e3, FIELD*1e3,
        -FIELD*1e3, FIELD*1e3
    ],
    origin="lower",
    cmap=cmap,
    vmin=0,
    vmax=1
)

ax_img.set_title(
    "INTERFERENCE PATTERN",
    color="#a8c7ff",
    fontsize=12,
    pad=12
)

ax_img.set_xlabel("X (mm)")
ax_img.set_ylabel("Y (mm)")
ax_img.set_facecolor("#050510")

# ---------- Radial intensity profile ----------

ax_profile = fig.add_axes([0.59, 0.52, 0.36, 0.35])

center = N // 2

profile_line, = ax_profile.plot(
    R_MM[center, center:],
    intensity[center, center:],
    color="#42d9ff",
    linewidth=1.8
)

ax_profile.set_title(
    "RADIAL INTENSITY PROFILE",
    color="#a8c7ff",
    fontsize=12
)

ax_profile.set_xlabel("Radius (mm)")
ax_profile.set_ylabel("Normalized intensity")

ax_profile.set_ylim(-0.05, 1.05)
ax_profile.set_xlim(0, FIELD*1e3)

ax_profile.grid(
    True,
    alpha=0.2,
    linestyle="--"
)

# ---------- Information panel ----------

info = fig.text(
    0.60, 0.43,
    "",
    fontsize=10,
    color="#c5d5ef",
    linespacing=1.8,
    family="monospace"
)

# ---------- Slider styling ----------

slider_color = "#263650"

def create_slider(position, label, vmin, vmax, initial, unit):

    ax = fig.add_axes(position)

    slider = Slider(
        ax,
        label,
        vmin,
        vmax,
        valinit=initial,
        color="#39b9d6",
        valfmt=f"%.3f {unit}"
    )

    ax.set_facecolor(slider_color)

    return slider


# ---------- Controls ----------

s_R = create_slider(
    [0.12, 0.255, 0.34, 0.025],
    "Curvature R (m)",
    0.2, 5.0, R0, "m"
)

s_lambda = create_slider(
    [0.12, 0.205, 0.34, 0.025],
    "Wavelength (nm)",
    400, 700, 550, "nm"
)

s_gap = create_slider(
    [0.12, 0.155, 0.34, 0.025],
    "Central gap (nm)",
    0, 500, 0, "nm"
)

s_n = create_slider(
    [0.12, 0.105, 0.34, 0.025],
    "Refractive index",
    1.0, 1.5, N_MEDIUM0, ""
)

s_visibility = create_slider(
    [0.62, 0.255, 0.30, 0.025],
    "Fringe visibility",
    0, 1, VISIBILITY0, ""
)


# ---------- Update function ----------

def update(val=None):

    R = s_R.val
    wavelength = s_lambda.val * 1e-9
    gap = s_gap.val * 1e-9
    n = s_n.val
    visibility = s_visibility.val

    new_intensity, new_thickness = calculate_intensity(
        R, wavelength, gap, n, visibility
    )

    # Update interference image
    im.set_data(new_intensity)

    # Update radial profile
    profile_line.set_ydata(
        new_intensity[center, center:]
    )

    # Calculate first dark ring, when it exists
    # 2*n*t = wavelength
    # t = gap + r^2/(2R)

    if gap < wavelength / (2*n):

        first_ring = np.sqrt(
            2 * R * (
                wavelength / (2*n) - gap
            )
        )

        ring_text = f"{first_ring*1e3:.4f} mm"

    else:
        ring_text = "No first dark ring"

    # Calculate statistics inside aperture
    aperture = RR <= FIELD

    mean_intensity = np.mean(new_intensity[aperture])

    max_intensity = np.max(new_intensity[aperture])
    min_intensity = np.min(new_intensity[aperture])

    info.set_text(
        f"OPTICAL PARAMETERS\n"
        f"------------------------------\n"
        f"Wavelength:      {wavelength*1e9:.1f} nm\n"
        f"Curvature R:     {R:.3f} m\n"
        f"Central gap:     {gap*1e9:.1f} nm\n"
        f"Refractive index:{n:.3f}\n"
        f"Visibility:      {visibility:.2f}\n\n"
        f"INTERFERENCE DATA\n"
        f"------------------------------\n"
        f"First dark ring: {ring_text}\n"
        f"Mean intensity:  {mean_intensity:.3f}\n"
        f"Intensity range: {min_intensity:.3f} - {max_intensity:.3f}"
    )

    fig.canvas.draw_idle()


# ---------- Buttons ----------

ax_reset = fig.add_axes([0.63, 0.105, 0.12, 0.055])

btn_reset = Button(
    ax_reset,
    "RESET",
    color="#263650",
    hovercolor="#3979a9"
)

ax_save = fig.add_axes([0.79, 0.105, 0.14, 0.055])

btn_save = Button(
    ax_save,
    "SAVE IMAGE",
    color="#176b68",
    hovercolor="#239c90"
)


def reset(event):

    s_R.reset()
    s_lambda.reset()
    s_gap.reset()
    s_n.reset()
    s_visibility.reset()


def save_image(event):

    fig.savefig(
        "newton_rings_result.png",
        dpi=200,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight"
    )

    print("Image saved: newton_rings_result.png")


btn_reset.on_clicked(reset)
btn_save.on_clicked(save_image)

# ---------- Connect sliders ----------

for slider in [s_R, s_lambda, s_gap, s_n, s_visibility]:
    slider.on_changed(update)

# ---------- Initial information ----------

update()

plt.show()
