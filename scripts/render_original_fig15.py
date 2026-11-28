import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import splprep, splev

def parse_pdb_ca(path):
    coords = []
    res_nums = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                res_id = int(line[22:26])
                if coords and res_id < res_nums[-1]:
                    break
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                res_nums.append(res_id)
    return np.array(res_nums), np.array(coords)

def render_ribbon_structure(ax, res_nums, coords, apr_range, title, elev=20, azim=45, ribbon_width=2.2):
    # Fit smooth B-spline curve through CA coordinates
    tck, u = splprep(coords.T, s=len(coords) * 0.15, k=3)
    u_dense = np.linspace(0, 1, len(coords) * 16)
    pts = np.array(splev(u_dense, tck)).T
    
    # Tangent vectors
    tangents = np.gradient(pts, axis=0)
    tangents /= (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8)
    
    # Smooth normal and binormal frames (Frenet-Serret with stable reference)
    ref = np.array([0.0, 0.0, 1.0])
    normals = np.cross(tangents, ref)
    mask = np.linalg.norm(normals, axis=1) < 1e-4
    if np.any(mask):
        normals[mask] = np.cross(tangents[mask], np.array([0.0, 1.0, 0.0]))
    normals /= (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
    
    binormals = np.cross(tangents, normals)
    binormals /= (np.linalg.norm(binormals, axis=1, keepdims=True) + 1e-8)
    
    # Map spline points to residue IDs
    res_interpolated = np.interp(u_dense, np.linspace(0, 1, len(res_nums)), res_nums)
    apr_start, apr_end = apr_range
    is_apr = (res_interpolated >= apr_start) & (res_interpolated <= apr_end)
    
    # Light direction vector (from upper-right viewer perspective)
    light_dir = np.array([0.5, 0.4, 0.8])
    light_dir /= np.linalg.norm(light_dir)
    
    # Extrude left and right ribbon edges
    left_edge = pts - binormals * (ribbon_width / 2.0)
    right_edge = pts + binormals * (ribbon_width / 2.0)
    
    # Build quad surface facets
    quads = []
    face_colors = []
    
    # Base palette
    c_blue = np.array([0.15, 0.35, 0.75])  # Marine/Royal Blue
    c_red = np.array([0.88, 0.15, 0.15])   # Vivid Crimson Red
    
    for i in range(len(pts) - 1):
        v1 = left_edge[i]
        v2 = right_edge[i]
        v3 = right_edge[i+1]
        v4 = left_edge[i+1]
        quads.append([v1, v2, v3, v4])
        
        # Facet normal for diffuse shading
        facet_norm = np.cross(v2 - v1, v4 - v1)
        norm_len = np.linalg.norm(facet_norm)
        if norm_len > 1e-8:
            facet_norm /= norm_len
        else:
            facet_norm = normals[i]
            
        # Diffuse + Ambient lighting
        intensity = 0.35 + 0.65 * max(0.0, float(np.dot(facet_norm, light_dir)))
        
        base_color = c_red if is_apr[i] else c_blue
        shaded_color = np.clip(base_color * intensity, 0.0, 1.0)
        face_colors.append(shaded_color)
        
    poly = Poly3DCollection(quads, facecolors=face_colors, edgecolors='none', alpha=0.96)
    poly.set_sort_zpos(None)
    ax.add_collection3d(poly)
    
    # Add subtle edge outlines for 3D cartoon boundary clarity
    for edge in [left_edge, right_edge]:
        for i in range(len(edge) - 1):
            e_col = (c_red * 0.7) if is_apr[i] else (c_blue * 0.65)
            ax.plot([edge[i, 0], edge[i+1, 0]],
                    [edge[i, 1], edge[i+1, 1]],
                    [edge[i, 2], edge[i+1, 2]],
                    color=e_col, linewidth=0.8, alpha=0.7)

    # Set coordinate limits with proper aspect ratio
    all_pts = pts
    max_range = np.array([all_pts[:, 0].max() - all_pts[:, 0].min(),
                          all_pts[:, 1].max() - all_pts[:, 1].min(),
                          all_pts[:, 2].max() - all_pts[:, 2].min()]).max() / 2.0
    mid_x = (all_pts[:, 0].max() + all_pts[:, 0].min()) * 0.5
    mid_y = (all_pts[:, 1].max() + all_pts[:, 1].min()) * 0.5
    mid_z = (all_pts[:, 2].max() + all_pts[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    
    ax.text2D(0.5, 0.02, title, transform=ax.transAxes,
              ha='center', va='bottom', fontsize=11, fontweight='bold', color='#1A202C')

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdb_dir = os.path.join(base_dir, 'data', 'pdbs')
    out_dir = os.path.join(base_dir, 'results', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    
    p_apoc2 = os.path.join(pdb_dir, '1i5j.pdb')
    p_gamma = os.path.join(pdb_dir, '1hk0.pdb')
    p_pc292 = os.path.join(pdb_dir, 'pc292.pdb')
    
    res_apoc2, coords_apoc2 = parse_pdb_ca(p_apoc2)
    res_gamma, coords_gamma = parse_pdb_ca(p_gamma)
    res_pc292, coords_pc292 = parse_pdb_ca(p_pc292)
    
    apr_exp_apoc2 = (60, 70)
    apr_pred_apoc2 = (61, 76)
    
    apr_exp_gamma = (80, 163)
    apr_pred_gamma = (91, 146)
    
    apr_exp_pc292 = (48, 96)
    apr_pred_pc292 = (46, 103)
    
    fig = plt.figure(figsize=(16, 9.5), facecolor='white')
    
    # Row 1: Experimental APRs
    ax_a = fig.add_subplot(2, 3, 1, projection='3d', facecolor='white')
    render_ribbon_structure(ax_a, res_apoc2, coords_apoc2, apr_exp_apoc2,
                            '(a) Experimental: Apolipoprotein C-II (Res 60–70)',
                            elev=30, azim=125, ribbon_width=2.4)
                            
    ax_c = fig.add_subplot(2, 3, 2, projection='3d', facecolor='white')
    render_ribbon_structure(ax_c, res_gamma, coords_gamma, apr_exp_gamma,
                            '(c) Experimental: γ-crystallin D (Res 80–163)',
                            elev=20, azim=55, ribbon_width=2.2)
                            
    ax_e = fig.add_subplot(2, 3, 3, projection='3d', facecolor='white')
    render_ribbon_structure(ax_e, res_pc292, coords_pc292, apr_exp_pc292,
                            '(e) Experimental: Chorion PC292 (Res 48–96)',
                            elev=25, azim=80, ribbon_width=2.0)
                            
    # Row 2: HyperAggNet Predicted APRs
    ax_b = fig.add_subplot(2, 3, 4, projection='3d', facecolor='white')
    render_ribbon_structure(ax_b, res_apoc2, coords_apoc2, apr_pred_apoc2,
                            '(b) HyperAggNet: Apolipoprotein C-II (Res 61–76)',
                            elev=30, azim=125, ribbon_width=2.4)
                            
    ax_d = fig.add_subplot(2, 3, 5, projection='3d', facecolor='white')
    render_ribbon_structure(ax_d, res_gamma, coords_gamma, apr_pred_gamma,
                            '(d) HyperAggNet: γ-crystallin D (Res 91–146)',
                            elev=20, azim=55, ribbon_width=2.2)
                            
    ax_f = fig.add_subplot(2, 3, 6, projection='3d', facecolor='white')
    render_ribbon_structure(ax_f, res_pc292, coords_pc292, apr_pred_pc292,
                            '(f) HyperAggNet: Chorion PC292 (Res 46–103)',
                            elev=25, azim=80, ribbon_width=2.0)

    fig.suptitle('Comparison of Experimental vs. HyperAggNet Predicted APRs across 3D Structures',
                 fontsize=15, fontweight='bold', y=0.98, color='#1A202C')
                 
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#D32F2F', lw=5.0, label='Aggregation-Prone Region (APR)'),
        Line2D([0], [0], color='#2B5C8F', lw=5.0, label='Soluble Non-Aggregating Scaffold')
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.94),
               ncol=2, frameon=True, facecolor='#F8F9FA', edgecolor='#CBD5E1', fontsize=12)
               
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.92])
    
    out_png = os.path.join(out_dir, 'fig15_apr_3d_structures.png')
    out_pdf = os.path.join(out_dir, 'fig15_apr_3d_structures.pdf')
    
    plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(out_pdf, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f'Successfully rendered genuine 3D molecular ribbons:')
    print(f'  PNG: {out_png}')
    print(f'  PDF: {out_pdf}')

if __name__ == '__main__':
    main()
