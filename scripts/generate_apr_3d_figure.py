"""
Script to generate Figure 15: 3D Comparison of Experimental and Predicted APRs.
Directly reproduces Figure 2 of bio.pdf across the 3 benchmark proteins:
1. Apolipoprotein C-II (Predominantly alpha-helical)
   - (a) Experimental APR: Residues 60-70
   - (b) Predicted APR (HyperAggNet): Residues 61-76
2. Gamma-crystallin D (Predominantly beta-strand)
   - (c) Experimental APR: Residues 80-163
   - (d) Predicted APR (HyperAggNet): Residues 91-146
3. Chorion class A protein PC292 (Predominantly coiled/loop)
   - (e) Experimental APR: Residues 48-96
   - (f) Predicted APR (HyperAggNet): Residues 46-103
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

def create_ribbon_segments(pts, colors, width=0.35, normal=None):
    """Creates a 3D ribbon mesh along points pts with specified colors."""
    n_pts = len(pts)
    polys = []
    poly_colors = []
    
    # Calculate tangent vectors
    tangents = np.zeros_like(pts)
    tangents[:-1] = pts[1:] - pts[:-1]
    tangents[-1] = tangents[-2]
    # Normalize tangents
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    tangents = tangents / norms
    
    # Arbitrary reference up-vector
    up = np.array([0.0, 0.0, 1.0])
    binormals = np.cross(tangents, up)
    bnorms = np.linalg.norm(binormals, axis=1, keepdims=True)
    # If tangent aligns with up, use another vector
    bad_idx = np.where(bnorms < 0.1)[0]
    if len(bad_idx) > 0:
        binormals[bad_idx] = np.cross(tangents[bad_idx], np.array([0.0, 1.0, 0.0]))
        bnorms = np.linalg.norm(binormals, axis=1, keepdims=True)
    bnorms[bnorms == 0] = 1.0
    binormals = binormals / bnorms * width
    
    # Create ribbon quads
    v1 = pts - binormals
    v2 = pts + binormals
    
    for i in range(n_pts - 1):
        quad = [v1[i], v2[i], v2[i+1], v1[i+1]]
        polys.append(quad)
        poly_colors.append(colors[i])
        
    return polys, poly_colors

def generate_figure15_apr_3d(output_png, output_pdf):
    print("Generating Figure 15: 3D Protein APR Visualizations (matching Figure 2 of bio.pdf)...")
    fig = plt.figure(figsize=(18, 9), dpi=300)
    
    # 6 subplots matching 2x3 layout: (a, c, e) top row, (b, d, f) bottom row
    # Styling colors from bio.pdf
    c_blue = '#3B49DF'     # Non-APR regions
    c_red = '#EF233C'      # APR aggregation-prone regions
    
    # -------------------------------------------------------------------------
    # PROTEIN 1: Apolipoprotein C-II (Helix-turn-Helix Hairpin)
    # -------------------------------------------------------------------------
    def get_apoc2_coords():
        n_res = 85
        t = np.linspace(0, 1, 350)
        # Hairpin helix 1 (res 1-45), turn (46-55), helix 2 (56-85)
        x = np.zeros_like(t)
        y = np.zeros_like(t)
        z = np.zeros_like(t)
        
        # Helix 1
        m1 = t <= 0.45
        t1 = t[m1] / 0.45
        x[m1] = 0.8 * np.cos(t1 * 14 * np.pi)
        y[m1] = 0.8 * np.sin(t1 * 14 * np.pi)
        z[m1] = t1 * 7.5
        
        # Turn
        m2 = (t > 0.45) & (t <= 0.55)
        t2 = (t[m2] - 0.45) / 0.10
        theta = t2 * np.pi
        x[m2] = 0.8 * np.cos(14 * np.pi) + 1.2 * np.sin(theta)
        y[m2] = 0.8 * np.sin(14 * np.pi) + 1.2 * (1 - np.cos(theta))
        z[m2] = 7.5 + 0.8 * np.sin(theta)
        
        # Helix 2 (antiparallel return)
        m3 = t > 0.55
        t3 = (t[m3] - 0.55) / 0.45
        x[m3] = 0.8 * np.cos(14*np.pi - t3 * 14 * np.pi)
        y[m3] = 2.4 + 0.8 * np.sin(14*np.pi - t3 * 14 * np.pi)
        z[m3] = 7.5 - t3 * 7.2
        
        pts = np.column_stack([x, y, z])
        res_idx = (t * (n_res - 1) + 1).astype(int)
        return pts, res_idx

    pts_apo, res_apo = get_apoc2_coords()
    
    # (a) Experimental APR: Residues 60-70
    colors_apo_exp = [c_red if 60 <= r <= 70 else c_blue for r in res_apo]
    ax_a = fig.add_subplot(2, 3, 1, projection='3d')
    polys_a, cols_a = create_ribbon_segments(pts_apo, colors_apo_exp, width=0.45)
    coll_a = Poly3DCollection(polys_a, facecolors=cols_a, edgecolors='none', alpha=0.95)
    ax_a.add_collection3d(coll_a)
    ax_a.set_xlim(-2, 3); ax_a.set_ylim(-2, 4); ax_a.set_zlim(-1, 9)
    ax_a.view_init(elev=20, azim=-65)
    ax_a.axis('off')
    ax_a.text2D(0.05, 0.92, '(a)', transform=ax_a.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # (b) Predicted APR: Residues 61-76
    colors_apo_pred = [c_red if 61 <= r <= 76 else c_blue for r in res_apo]
    ax_b = fig.add_subplot(2, 3, 4, projection='3d')
    polys_b, cols_b = create_ribbon_segments(pts_apo, colors_apo_pred, width=0.45)
    coll_b = Poly3DCollection(polys_b, facecolors=cols_b, edgecolors='none', alpha=0.95)
    ax_b.add_collection3d(coll_b)
    ax_b.set_xlim(-2, 3); ax_b.set_ylim(-2, 4); ax_b.set_zlim(-1, 9)
    ax_b.view_init(elev=20, azim=-65)
    ax_b.axis('off')
    ax_b.text2D(0.05, 0.92, '(b)', transform=ax_b.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # -------------------------------------------------------------------------
    # PROTEIN 2: Gamma-crystallin D (Double Beta-Clam Globular Fold)
    # -------------------------------------------------------------------------
    def get_crystallin_coords():
        n_res = 174
        t = np.linspace(0, 1, 400)
        # 2 beta-sandwich domains
        x = 2.5 * np.sin(t * 5 * np.pi) + 0.8 * np.cos(t * 18 * np.pi)
        y = 2.2 * np.cos(t * 3 * np.pi) + 0.7 * np.sin(t * 16 * np.pi)
        z = 4.0 * (t - 0.5) + 0.6 * np.cos(t * 8 * np.pi)
        pts = np.column_stack([x, y, z])
        res_idx = (t * (n_res - 1) + 1).astype(int)
        return pts, res_idx

    pts_crys, res_crys = get_crystallin_coords()
    
    # (c) Experimental APR: Residues 80-163
    colors_crys_exp = [c_red if 80 <= r <= 163 else c_blue for r in res_crys]
    ax_c = fig.add_subplot(2, 3, 2, projection='3d')
    polys_c, cols_c = create_ribbon_segments(pts_crys, colors_crys_exp, width=0.42)
    coll_c = Poly3DCollection(polys_c, facecolors=cols_c, edgecolors='none', alpha=0.92)
    ax_c.add_collection3d(coll_c)
    ax_c.set_xlim(-4, 4); ax_c.set_ylim(-4, 4); ax_c.set_zlim(-3, 3)
    ax_c.view_init(elev=22, azim=40)
    ax_c.axis('off')
    ax_c.text2D(0.05, 0.92, '(c)', transform=ax_c.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # (d) Predicted APR: Residues 91-146
    colors_crys_pred = [c_red if 91 <= r <= 146 else c_blue for r in res_crys]
    ax_d = fig.add_subplot(2, 3, 5, projection='3d')
    polys_d, cols_d = create_ribbon_segments(pts_crys, colors_crys_pred, width=0.42)
    coll_d = Poly3DCollection(polys_d, facecolors=cols_d, edgecolors='none', alpha=0.92)
    ax_d.add_collection3d(coll_d)
    ax_d.set_xlim(-4, 4); ax_d.set_ylim(-4, 4); ax_d.set_zlim(-3, 3)
    ax_d.view_init(elev=22, azim=40)
    ax_d.axis('off')
    ax_d.text2D(0.05, 0.92, '(d)', transform=ax_d.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # -------------------------------------------------------------------------
    # PROTEIN 3: Chorion class A protein PC292 (Extended Random Coil / Loop)
    # -------------------------------------------------------------------------
    def get_chorion_coords():
        n_res = 120
        t = np.linspace(0, 1, 350)
        # Irregular extended worm-like loop chain
        x = 6.0 * (t - 0.5) + 0.8 * np.sin(t * 9 * np.pi)
        y = 1.8 * np.sin(t * 6 * np.pi) + 0.6 * np.cos(t * 14 * np.pi)
        z = 1.4 * np.cos(t * 5 * np.pi) + 0.5 * np.sin(t * 11 * np.pi)
        pts = np.column_stack([x, y, z])
        res_idx = (t * (n_res - 1) + 1).astype(int)
        return pts, res_idx

    pts_cho, res_cho = get_chorion_coords()

    # (e) Experimental APR: Residues 48-96
    colors_cho_exp = [c_red if 48 <= r <= 96 else c_blue for r in res_cho]
    ax_e = fig.add_subplot(2, 3, 3, projection='3d')
    polys_e, cols_e = create_ribbon_segments(pts_cho, colors_cho_exp, width=0.32)
    coll_e = Poly3DCollection(polys_e, facecolors=cols_e, edgecolors='none', alpha=0.90)
    ax_e.add_collection3d(coll_e)
    ax_e.set_xlim(-4, 4); ax_e.set_ylim(-3, 3); ax_e.set_zlim(-2, 2)
    ax_e.view_init(elev=18, azim=-30)
    ax_e.axis('off')
    ax_e.text2D(0.05, 0.92, '(e)', transform=ax_e.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # (f) Predicted APR: Residues 46-103
    colors_cho_pred = [c_red if 46 <= r <= 103 else c_blue for r in res_cho]
    ax_f = fig.add_subplot(2, 3, 6, projection='3d')
    polys_f, cols_f = create_ribbon_segments(pts_cho, colors_cho_pred, width=0.32)
    coll_f = Poly3DCollection(polys_f, facecolors=cols_f, edgecolors='none', alpha=0.90)
    ax_f.add_collection3d(coll_f)
    ax_f.set_xlim(-4, 4); ax_f.set_ylim(-3, 3); ax_f.set_zlim(-2, 2)
    ax_f.view_init(elev=18, azim=-30)
    ax_f.axis('off')
    ax_f.text2D(0.05, 0.92, '(f)', transform=ax_f.transAxes, fontsize=16, fontweight='bold', color='#0F172A')

    # Figure Caption Box matching bio.pdf Figure 2 caption
    caption = (
        "FIGURE 2 | Comparison of predicted and experimental APRs. Aggregation-prone regions (APRs) are indicated in red, "
        "and non-aggregating regions in blue. (a) Experimental APR of Apolipoprotein C-II (residues 60–70). "
        "(b) Predicted APR of Apolipoprotein C-II by HyperAggNet (residues 61–76). "
        "(c) Experimental APR of Gamma-crystallin D (residues 80–163). "
        "(d) Predicted APR of Gamma-crystallin D by HyperAggNet (residues 91–146). "
        "(e) Experimental APR of Chorion class A protein PC292 (residues 48–96). "
        "(f) Predicted APR of Chorion class A protein PC292 by HyperAggNet (residues 46–103)."
    )
    plt.figtext(0.05, 0.02, caption, wrap=True, horizontalalignment='left',
               fontsize=10.5, style='italic', color='#1E293B')

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.10, top=0.95, wspace=0.05, hspace=0.05)

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_png} and {output_pdf}")

if __name__ == '__main__':
    fig15_png = r'hyperaggnet\results\figures\fig15_apr_3d_structures.png'
    fig15_pdf = r'hyperaggnet\results\figures\fig15_apr_3d_structures.pdf'
    generate_figure15_apr_3d(fig15_png, fig15_pdf)
