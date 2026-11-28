import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev

def parse_pdb_ca(path):
    coords = []
    res_nums = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                res_id = int(line[22:26])
                # For NMR structures with multiple models, take first model
                if coords and res_id < res_nums[-1]:
                    break
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                res_nums.append(res_id)
    return np.array(res_nums), np.array(coords)

def render_protein_panel(ax, res_nums, coords, apr_range, title, elev=20, azim=45):
    # Fit smooth 3D spline through CA trace
    tck, u = splprep(coords.T, s=0, k=3)
    u_dense = np.linspace(0, 1, len(coords) * 25)
    x, y, z = splev(u_dense, tck)
    
    # Map spline points to residue numbers
    res_interpolated = np.interp(u_dense, np.linspace(0, 1, len(res_nums)), res_nums)
    apr_start, apr_end = apr_range
    is_apr = (res_interpolated >= apr_start) & (res_interpolated <= apr_end)
    
    # Depth-cueing lighting simulation
    # Viewing angle unit vector
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)
    view_vec = np.array([
        np.cos(elev_rad) * np.sin(azim_rad),
        -np.cos(elev_rad) * np.cos(azim_rad),
        np.sin(elev_rad)
    ])
    
    # Render segments with depth-shaded ribbon styling
    n_pts = len(x)
    for i in range(n_pts - 1):
        pt1 = np.array([x[i], y[i], z[i]])
        pt2 = np.array([x[i+1], y[i+1], z[i+1]])
        mid = (pt1 + pt2) / 2.0
        
        # Depth cue factor
        depth_val = np.dot(mid, view_vec)
        
        if is_apr[i]:
            # Vivid APR Red with depth shading
            base_col = np.array([0.85, 0.12, 0.12])
        else:
            # Royal Marine Blue with depth shading
            base_col = np.array([0.16, 0.35, 0.72])
            
        # Subtle lighting adjustment
        col = np.clip(base_col * (0.85 + 0.25 * (depth_val / (np.max(coords) + 1e-5))), 0.0, 1.0)
        
        # Draw backbone ribbon segment
        lw = 3.6 if is_apr[i] else 2.6
        ax.plot([x[i], x[i+1]], [y[i], y[i+1]], [z[i], z[i+1]],
                color=col, linewidth=lw, solid_capstyle='round')

    # Styling clean publication appearance (no axis box, white background)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    
    # Add title inside panel
    ax.text2D(0.5, 0.02, title, transform=ax.transAxes,
              ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#1A202C')

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdb_dir = os.path.join(base_dir, 'data', 'pdbs')
    out_dir = os.path.join(base_dir, 'results', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    
    # Paths to the 3 proteins
    p_apoc2 = os.path.join(pdb_dir, '1i5j.pdb')
    p_gamma = os.path.join(pdb_dir, '1hk0.pdb')
    p_pc292 = os.path.join(pdb_dir, 'pc292.pdb')
    
    res_apoc2, coords_apoc2 = parse_pdb_ca(p_apoc2)
    res_gamma, coords_gamma = parse_pdb_ca(p_gamma)
    res_pc292, coords_pc292 = parse_pdb_ca(p_pc292)
    
    # APR ranges: (start, end)
    # 1. Apolipoprotein C-II (PDB: 1I5J)
    apr_exp_apoc2 = (60, 70)
    apr_pred_apoc2 = (61, 76)
    
    # 2. Human gamma-crystallin D (PDB: 1HK0)
    apr_exp_gamma = (80, 163)
    apr_pred_gamma = (91, 146)
    
    # 3. Chorion class A PC292 (AF: P02846)
    apr_exp_pc292 = (48, 96)
    apr_pred_pc292 = (46, 103)
    
    # Create 2x3 publication figure
    fig = plt.figure(figsize=(15, 9), facecolor='white')
    
    # Row 1: Experimental APRs
    # Panel (a): Apolipoprotein C-II (Exp)
    ax_a = fig.add_subplot(2, 3, 1, projection='3d', facecolor='white')
    render_protein_panel(ax_a, res_apoc2, coords_apoc2, apr_exp_apoc2,
                         '(a) Experimental: Apolipoprotein C-II (Res 60-70)',
                         elev=25, azim=110)
                         
    # Panel (c): gamma-crystallin D (Exp)
    ax_c = fig.add_subplot(2, 3, 2, projection='3d', facecolor='white')
    render_protein_panel(ax_c, res_gamma, coords_gamma, apr_exp_gamma,
                         '(c) Experimental: γ-crystallin D (Res 80-163)',
                         elev=15, azim=40)
                         
    # Panel (e): Chorion PC292 (Exp)
    ax_e = fig.add_subplot(2, 3, 3, projection='3d', facecolor='white')
    render_protein_panel(ax_e, res_pc292, coords_pc292, apr_exp_pc292,
                         '(e) Experimental: Chorion PC292 (Res 48-96)',
                         elev=20, azim=70)
                         
    # Row 2: HyperAggNet Predicted APRs
    # Panel (b): Apolipoprotein C-II (Pred)
    ax_b = fig.add_subplot(2, 3, 4, projection='3d', facecolor='white')
    render_protein_panel(ax_b, res_apoc2, coords_apoc2, apr_pred_apoc2,
                         '(b) HyperAggNet Predicted: Apolipoprotein C-II (Res 61-76)',
                         elev=25, azim=110)
                         
    # Panel (d): gamma-crystallin D (Pred)
    ax_d = fig.add_subplot(2, 3, 5, projection='3d', facecolor='white')
    render_protein_panel(ax_d, res_gamma, coords_gamma, apr_pred_gamma,
                         '(d) HyperAggNet Predicted: γ-crystallin D (Res 91-146)',
                         elev=15, azim=40)
                         
    # Panel (f): Chorion PC292 (Pred)
    ax_f = fig.add_subplot(2, 3, 6, projection='3d', facecolor='white')
    render_protein_panel(ax_f, res_pc292, coords_pc292, apr_pred_pc292,
                         '(f) HyperAggNet Predicted: Chorion PC292 (Res 46-103)',
                         elev=20, azim=70)

    # Supertitle and legend
    fig.suptitle('Comparison of Experimental vs. HyperAggNet Predicted APRs across 3D Structures',
                 fontsize=14, fontweight='bold', y=0.98, color='#1A202C')
                 
    # Custom Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#D32F2F', lw=3.5, label='Aggregation-Prone Region (APR)'),
        Line2D([0], [0], color='#2B5C8F', lw=3.0, label='Soluble Non-Aggregating Scaffold')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.94),
               ncol=2, frameon=True, facecolor='#F8F9FA', edgecolor='#CBD5E1', fontsize=11)
               
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.92])
    
    # Save 300 DPI PNG & PDF
    out_png = os.path.join(out_dir, 'fig15_apr_3d_structures.png')
    out_pdf = os.path.join(out_dir, 'fig15_apr_3d_structures.pdf')
    
    plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f'Successfully generated original 3D molecular structures at:')
    print(f'  - PNG: {out_png}')
    print(f'  - PDF: {out_pdf}')

if __name__ == '__main__':
    main()
