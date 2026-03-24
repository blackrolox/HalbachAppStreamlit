import streamlit as st
import magpylib as magpy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib
from matplotlib.colors import LogNorm, SymLogNorm
from scipy.spatial.transform import Rotation as R

# Force Matplotlib to non-interactive mode
matplotlib.use('Agg')

st.set_page_config(layout="wide", page_title="Halbach Analytics Pro")
st.title("🧲 Ultimate Multi-Ring Halbach Analyzer")

# --- 1. Sidebar Inputs ---
with st.sidebar:
    st.header("🎨 Visualization Styles")
    cmap_intensity = st.selectbox("Intensity Colormap (|B|, |G|)", ["magma", "viridis", "plasma", "inferno"], index=0)
    cmap_gradient = st.selectbox("Gradient/Component Colormap", ["RdBu_r", "seismic", "coolwarm", "PuOr"], index=0)

    # NEW: Log Scale Toggle
    use_log = st.checkbox("Use Logarithmic Scale", value=False,
                          help="Helpful for visualizing weak leakage fields outside the array.")

    st.header("📐 Physical Properties")
    dim = st.number_input("Cuboid Side (mm)", value=10.0)
    br_unit = st.radio("Input Unit for Br", ["mT (milliTesla)", "T (Tesla)"], index=0)
    br_input = st.number_input("Remanent Field (Br)", value=1000.0 if "mT" in br_unit else 1.0)
    br_tesla = br_input / 1000.0 if "mT" in br_unit else br_input

    st.header("🎡 Geometry & Spacing")
    num_rings = st.radio("Number of Active Rings", [1, 2, 3], index=0)
    num_magnets = st.slider("Magnets per Ring", 4, 32, 16)
    r1 = st.slider("Base Radius (mm)", 10, 150, 40)
    sep12 = st.slider("Spacing Ring 1-2 (mm)", 0, 100, 20) if num_rings >= 2 else 0
    sep23 = st.slider("Spacing Ring 2-3 (mm)", 0, 100, 20) if num_rings >= 3 else 0

    radii = [r1]
    if num_rings >= 2: radii.append(r1 + sep12)
    if num_rings >= 3: radii.append(r1 + sep12 + sep23)

    st.header("🔄 Orientation & Clocking")
    ring_modes, ring_manual_angles, ring_clocking = [], [], []
    for i in range(num_rings):
        st.subheader(f"Ring {i + 1}")
        c_a, c_b = st.columns(2)
        with c_a:
            m = st.selectbox(f"Mode R{i + 1}", ["Halbach k=1", "Radial", "Tangential", "Manual"], key=f"m_{i}")
        with c_b:
            clock = st.slider(f"Clocking R{i + 1}°", -180, 180, 0, key=f"c_{i}")
        ring_modes.append(m);
        ring_clocking.append(np.radians(clock))
        m_angs = []
        if m == "Manual":
            with st.expander(f"R{i + 1} Manual Angles"):
                for j in range(num_magnets):
                    a = st.number_input(f"R{i + 1} M{j + 1}", value=float(j * (360 / num_magnets)), key=f"a_{i}_{j}")
                    m_angs.append(np.radians(a))
        ring_manual_angles.append(m_angs)


# --- 2. Construction & App Logic ---
def run_app():
    coll = magpy.Collection()
    viz_data = []
    for r_idx, r in enumerate(radii):
        phi_list = np.linspace(0, 2 * np.pi, num_magnets, endpoint=False)
        curr_m, g_rot = ring_modes[r_idx], ring_clocking[r_idx]
        for i, phi in enumerate(phi_list):
            pos_phi = phi + g_rot
            pos = (r * np.cos(pos_phi), r * np.sin(pos_phi), 0)
            if curr_m == "Halbach k=1":
                mag_angle = 2 * phi + g_rot
            elif curr_m == "Radial":
                mag_angle = pos_phi
            elif curr_m == "Tangential":
                mag_angle = pos_phi + np.pi / 2
            else:
                mag_angle = ring_manual_angles[r_idx][i] + g_rot
            try:
                mag = magpy.magnet.Cuboid(polarization=(br_tesla, 0, 0), dimension=(dim, dim, dim), position=pos)
            except:
                mag = magpy.magnet.Cuboid(magnetization=(br_tesla * 1000, 0, 0), dimension=(dim, dim, dim),
                                          position=pos)
            mag.rotate(R.from_rotvec(mag_angle * np.array([0, 0, 1])), anchor=pos)
            coll.add(mag)
            viz_data.append({'x': pos[0], 'y': pos[1], 'angle': mag_angle})

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("🛠️ Array Preview (Blue=N, Red=S)")
        fig_geo, ax = plt.subplots(figsize=(6, 6))
        for item in viz_data:
            x, y, theta = item['x'], item['y'], item['angle']
            for j in range(12):
                rect = patches.Rectangle((-dim / 2 + j * (dim / 12), -dim / 2), dim / 12, dim,
                                         facecolor=plt.cm.RdBu(j / 11))
                t = matplotlib.transforms.Affine2D().rotate(theta).translate(x, y) + ax.transData
                rect.set_transform(t);
                ax.add_patch(rect)
            border = patches.Rectangle((-dim / 2, -dim / 2), dim, dim, fill=False, edgecolor='black', linewidth=0.8)
            border.set_transform(t);
            ax.add_patch(border)
        limit = (max(radii) + dim) * 1.2
        ax.set_xlim(-limit, limit);
        ax.set_ylim(-limit, limit);
        ax.set_aspect('equal');
        st.pyplot(fig_geo)

    with col2:
        st.subheader("📊 Physics Results")
        plot_type = st.selectbox("Select Plot Type",
                                 ["Field Intensity (|B|)", "Field Component (Bx)", "Field Component (By)",
                                  "Gradient Magnitude (|G|)", "X-Gradient (dB/dx)", "Y-Gradient (dB/dy)"])

        if st.button("🚀 Run Analysis", use_container_width=True):
            xs = np.linspace(-limit, limit, 100);
            ys = np.linspace(-limit, limit, 100)
            grid = np.array([[(xg, yg, 0) for xg in xs] for yg in ys])
            with st.spinner("Calculating..."):
                B = coll.getB(grid);
                Bx, By = B[:, :, 0], B[:, :, 1];
                B_norm = np.linalg.norm(B, axis=2)
                grad_y, grad_x = np.gradient(B_norm, ys[1] - ys[0], xs[1] - xs[0]);
                grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

            is_comp = any(x in plot_type for x in ["Bx", "By", "dx", "dy"])
            if plot_type == "Field Intensity (|B|)":
                data, lbl = B_norm, "|B| [T]"
            elif plot_type == "Field Component (Bx)":
                data, lbl = Bx, "Bx [T]"
            elif plot_type == "Field Component (By)":
                data, lbl = By, "By [T]"
            elif plot_type == "Gradient Magnitude (|G|)":
                data, lbl = grad_mag, "|G| [T/mm]"
            elif plot_type == "X-Gradient (dB/dx)":
                data, lbl = grad_x, "dB/dx [T/mm]"
            else:
                data, lbl = grad_y, "dB/dy [T/mm]"

            fig_res, ax_res = plt.subplots(figsize=(8, 7))

            # --- SCALE LOGIC ---
            norm = None
            if use_log:
                if is_comp:
                    # Symmetric log for components with positive and negative values
                    linthresh = np.max(np.abs(data)) * 0.01 if np.max(np.abs(data)) > 0 else 1e-6
                    norm = SymLogNorm(linthresh=linthresh, vmin=-np.max(np.abs(data)), vmax=np.max(np.abs(data)))
                else:
                    # Standard log for intensity (must be > 0)
                    data_min = data[data > 0].min() if np.any(data > 0) else 1e-9
                    norm = LogNorm(vmin=data_min, vmax=data.max())

            v_max = np.max(np.abs(data)) if is_comp else None
            cp = ax_res.contourf(xs, ys, data, levels=100, cmap=cmap_gradient if is_comp else cmap_intensity,
                                 norm=norm, vmin=-v_max if (is_comp and not use_log) else None,
                                 vmax=v_max if (is_comp and not use_log) else None)

            plt.colorbar(cp, ax=ax_res, label=lbl + (" (Log Scale)" if use_log else ""))
            ax_res.streamplot(xs, ys, Bx, By, color=(1, 1, 1, 0.4), density=1.2)
            ax_res.set_aspect('equal');
            st.pyplot(fig_res)


if __name__ == "__main__":
    run_app()