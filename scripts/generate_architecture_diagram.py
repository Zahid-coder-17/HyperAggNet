"""
Script to generate Figure 1: Schematic of the HyperAggNet Framework.
Matches the professional, high-resolution aesthetic of Figure 1 in the Protein Science paper (bio.pdf),
while clearly highlighting HyperAggNet's novel contributions:
- HyperAPNet (Tri-Modal Gated Cross-Attention + HyperGQE)
- HyperAPRNet (Structure-Informed Residue Profile & Boundary Refinement)
- Dedicated HyperGQE (Hypernetwork-Guided Grouped Query Attention) mechanism zoom-in box!
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np
import os

def create_hyperaggnet_architecture_figure(output_png, output_pdf):
    # Dimensions: 18 x 11.5 inches for crisp 300 DPI publication quality
    fig, ax = plt.subplots(figsize=(19, 12), dpi=300)
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Color Palette (Modern, soft scientific colors matching Fig 1)
    c_bg_panel = "#F8F9FA"
    c_border_panel = "#DDE2E5"
    c_esm = "#FEE2E2"        # Soft coral/red for ESM2
    c_esm_border = "#F87171"
    c_feat = "#E0E7FF"       # Soft indigo for AAindex
    c_feat_border = "#818CF8"
    c_struct = "#EDE9FE"     # Soft purple for AlphaFold/Structure
    c_struct_border = "#A78BFA"
    c_hypergqe = "#ECFDF5"   # Soft emerald for HyperGQE
    c_hypergqe_border = "#34D399"
    c_fusion = "#FEF3C7"     # Soft amber for Fusion
    c_fusion_border = "#FBBF24"
    c_head = "#FCE7F3"       # Soft pink for prediction head
    c_head_border = "#F472B6"
    c_arrow = "#4B5563"      # Charcoal gray for flow arrows

    # -------------------------------------------------------------
    # 1. Main Submodule Panels (HyperAPNet Top, HyperAPRNet Bottom)
    # -------------------------------------------------------------
    # Top Panel: HyperAPNet
    panel_ap = FancyBboxPatch((0.4, 6.2), 18.2, 5.3, boxstyle="round,pad=0.2",
                              facecolor="#FAFCFD", edgecolor="#CBD5E1", linewidth=1.5, zorder=0)
    ax.add_patch(panel_ap)

    # Bottom Panel: HyperAPRNet
    panel_apr = FancyBboxPatch((0.4, 0.5), 18.2, 5.4, boxstyle="round,pad=0.2",
                               facecolor="#FAFCFD", edgecolor="#CBD5E1", linewidth=1.5, zorder=0)
    ax.add_patch(panel_apr)

    # Dividing dashed line between modules
    ax.plot([0.4, 18.6], [6.05, 6.05], color="#94A3B8", linestyle="--", linewidth=1.8, zorder=1)

    # Side Labels (HyperAPNet & HyperAPRNet vertical banners)
    banner_ap = FancyBboxPatch((0.6, 6.5), 0.7, 4.7, boxstyle="round,pad=0.1",
                               facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(banner_ap)
    ax.text(0.95, 8.85, "HyperAPNet", rotation=90, ha='center', va='center',
            fontsize=15, fontweight='bold', color="#1E293B")

    banner_apr = FancyBboxPatch((0.6, 0.8), 0.7, 4.8, boxstyle="round,pad=0.1",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(banner_apr)
    ax.text(0.95, 3.2, "HyperAPRNet", rotation=90, ha='center', va='center',
            fontsize=15, fontweight='bold', color="#1E293B")

    # Helper function for text inside rounded boxes
    def draw_box(x, y, w, h, text, subtext="", fc="#FFFFFF", ec="#000000", lw=1.5, fontsize=11, sub_fontsize=9):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(box)
        if subtext:
            ax.text(x + w/2, y + h/2 + 0.15, text, ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color="#0F172A", zorder=3)
            ax.text(x + w/2, y + h/2 - 0.22, subtext, ha='center', va='center',
                    fontsize=sub_fontsize, color="#475569", zorder=3)
        else:
            ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color="#0F172A", zorder=3)
        return box

    def draw_arrow(start, end, label="", label_pos=(0.5, 0.5), color=c_arrow, lw=1.6, ls='-'):
        arrow = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=16,
                                color=color, linewidth=lw, linestyle=ls, zorder=4)
        ax.add_patch(arrow)
        if label:
            mx = start[0] + (end[0] - start[0]) * label_pos[0]
            my = start[1] + (end[1] - start[1]) * label_pos[1]
            ax.text(mx, my, label, ha='center', va='center', fontsize=8.5,
                    fontweight='bold', color="#334155", backgroundcolor="#FFFFFF", zorder=5)

    # =========================================================================
    # TOP PANEL: HyperAPNet (Amyloid Peptide Classification)
    # =========================================================================
    # Input: Peptide sequence (beads representation like Fig 1)
    ax.text(2.2, 10.8, "Input Peptide", ha='center', fontsize=12, fontweight='bold', color="#1E293B")
    amino_acids = ['Y', 'V', 'E', 'Y', 'I', 'G']
    aa_colors = ['#BAE6FD', '#FDE047', '#FCA5A5', '#BAE6FD', '#86EFAC', '#E9D5FF']
    for idx, (aa, col) in enumerate(zip(amino_acids, aa_colors)):
        y_pos = 10.3 - idx * 0.55
        x_pos = 2.2 + (0.12 if idx % 2 == 1 else -0.12)
        c = Circle((x_pos, y_pos), 0.23, facecolor=col, edgecolor="#64748B", linewidth=1.2, zorder=3)
        ax.add_patch(c)
        ax.text(x_pos, y_pos, aa, ha='center', va='center', fontsize=9.5, fontweight='bold', color="#1E293B", zorder=4)

    # Branching arrows from Peptide
    draw_arrow((2.6, 9.2), (3.4, 10.0))
    draw_arrow((2.6, 8.8), (3.4, 8.0))

    # Encoder Boxes
    draw_box(3.4, 9.5, 1.8, 1.0, "ESM-2", "(650M Frozen)", fc=c_esm, ec=c_esm_border)
    draw_box(3.4, 7.5, 1.8, 1.0, "AAindex", "(Physicochemical)", fc=c_feat, ec=c_feat_border)

    # Embeddings Representation
    draw_arrow((5.2, 10.0), (5.9, 10.0))
    draw_arrow((5.2, 8.0), (5.9, 8.0))

    # ESM Embedding vector blocks
    ax.text(6.8, 10.7, "ESM Embedding (d=320)", ha='center', fontsize=9, fontweight='bold', color="#475569")
    for i in range(8):
        col = "#FCA5A5" if i % 2 == 0 else "#F87171"
        rect = Rectangle((5.9 + i*0.22, 9.75), 0.19, 0.5, facecolor=col, edgecolor="#DC2626", linewidth=0.8, zorder=3)
        ax.add_patch(rect)

    # AAindex Embedding vector blocks
    ax.text(6.8, 8.7, "AAindex Scales (d=10)", ha='center', fontsize=9, fontweight='bold', color="#475569")
    for i in range(8):
        col = "#93C5FD" if i % 2 == 0 else "#60A5FA"
        rect = Rectangle((5.9 + i*0.22, 7.75), 0.19, 0.5, facecolor=col, edgecolor="#2563EB", linewidth=0.8, zorder=3)
        ax.add_patch(rect)

    # Gated Cross-Attention Fusion
    ax.plot([7.8, 8.3], [10.0, 9.0], color=c_arrow, lw=1.5)
    ax.plot([7.8, 8.3], [8.0, 9.0], color=c_arrow, lw=1.5)
    draw_arrow((8.3, 9.0), (8.7, 9.0))

    draw_box(8.7, 8.35, 2.0, 1.3, "Gated Cross-", "Attention Fusion", fc=c_fusion, ec=c_fusion_border)

    # Arrow into HyperGQE Attention Core
    draw_arrow((10.7, 9.0), (11.4, 9.0))

    # Core Innovation Box: HyperGQE
    draw_box(11.4, 7.8, 2.8, 2.4, "HyperGQE Attention", "8 Query : 2 KV Heads\n+ Low-Rank Hypernetwork\n(ΔQ = XU ⊙ zV)",
             fc=c_hypergqe, ec=c_hypergqe_border, lw=2.0, fontsize=12, sub_fontsize=9)

    # Highlight tag on HyperGQE
    tag = FancyBboxPatch((12.0, 10.0), 1.6, 0.42, boxstyle="round,pad=0.08",
                         facecolor="#10B981", edgecolor="#059669", linewidth=1.0, zorder=5)
    ax.add_patch(tag)
    ax.text(12.8, 10.21, "75% KV SAVED", ha='center', va='center', fontsize=8.5,
            fontweight='heavy', color="#FFFFFF", zorder=6)

    # Arrow into Classifier Head
    draw_arrow((14.2, 9.0), (15.0, 9.0))

    # Classifier Box
    draw_box(15.0, 8.25, 1.4, 1.5, "MLP", "Classifier", fc=c_head, ec=c_head_border)

    # Final AP Score and Outcome
    draw_arrow((16.4, 9.0), (17.0, 9.0))
    ax.text(17.1, 10.0, "AP Score", ha='center', fontsize=10, fontweight='bold', color="#1E293B")
    
    # Gradient Bar for AP Score
    grad = np.linspace(0, 1, 100).reshape(-1, 1)
    ax.imshow(grad, extent=[17.0, 17.2, 8.3, 9.7], cmap='coolwarm', aspect='auto', zorder=3)
    ax.plot([17.0, 17.2, 17.2, 17.0, 17.0], [8.3, 8.3, 9.7, 9.7, 8.3], color="#475569", lw=1.0, zorder=4)

    # Outcomes: Amyloid vs Non-amyloid
    draw_arrow((17.3, 9.3), (17.7, 9.6))
    draw_arrow((17.3, 8.7), (17.7, 8.4))

    box_amyloid = FancyBboxPatch((17.7, 9.4), 0.8, 0.45, boxstyle="round,pad=0.08",
                                 facecolor="#FEE2E2", edgecolor="#EF4444", lw=1.2, zorder=3)
    ax.add_patch(box_amyloid)
    ax.text(18.1, 9.62, "Amyloid", ha='center', va='center', fontsize=8.5, fontweight='bold', color="#991B1B", zorder=4)

    box_non = FancyBboxPatch((17.7, 8.15), 0.8, 0.45, boxstyle="round,pad=0.08",
                             facecolor="#E0E7FF", edgecolor="#6366F1", lw=1.2, zorder=3)
    ax.add_patch(box_non)
    ax.text(18.1, 8.37, "Non-amyloid", ha='center', va='center', fontsize=7.5, fontweight='bold', color="#3730A3", zorder=4)


    # =========================================================================
    # BOTTOM PANEL: HyperAPRNet (Aggregation-Prone Region Identification)
    # =========================================================================
    # Input: Full Length Protein
    ax.text(2.2, 5.2, "Input Protein", ha='center', fontsize=12, fontweight='bold', color="#1E293B")
    protein_aas = ['E', 'G', 'I', 'G', 'N', 'V', 'A', 'V', 'A', 'G', 'E']
    for idx, aa in enumerate(protein_aas[:8]):
        y_pos = 4.8 - idx * 0.5
        x_pos = 2.2 + (0.14 if idx % 2 == 1 else -0.14)
        col = aa_colors[idx % len(aa_colors)]
        c = Circle((x_pos, y_pos), 0.22, facecolor=col, edgecolor="#64748B", linewidth=1.2, zorder=3)
        ax.add_patch(c)
        ax.text(x_pos, y_pos, aa, ha='center', va='center', fontsize=9, fontweight='bold', color="#1E293B", zorder=4)

    # Branching arrows to Submodules
    draw_arrow((2.6, 3.8), (3.4, 4.4))
    draw_arrow((2.6, 3.0), (3.4, 2.0))

    # APNet Sliding Window Block
    draw_box(3.4, 3.9, 1.8, 1.0, "HyperAPNet", "(Windowed Scan)", fc="#FEE2E2", ec="#F87171")
    # AlphaFold2 / Structure Block
    draw_box(3.4, 1.5, 1.8, 1.0, "AlphaFold2", "(3D Coordinates)", fc=c_struct, ec=c_struct_border)

    # Arrows to representations
    draw_arrow((5.2, 4.4), (6.0, 4.4))
    draw_arrow((5.2, 2.0), (6.0, 2.0))

    # Sliding Peptide Score Matrix (visual grid)
    ax.text(7.0, 5.1, "Sliding Hexapeptide Scores", ha='center', fontsize=9.5, fontweight='bold', color="#475569")
    for r in range(3):
        for c_idx in range(6):
            val = np.sin(r + c_idx) * 0.5 + 0.5
            col = "#FCA5A5" if val > 0.5 else "#93C5FD"
            circ = Circle((6.2 + c_idx * 0.32, 4.65 - r * 0.32), 0.12, facecolor=col, edgecolor="#64748B", lw=0.8, zorder=3)
            ax.add_patch(circ)

    # 3D Structural Contact & RSA Map
    ax.text(7.0, 2.8, "3D Structural RSA & Contacts", ha='center', fontsize=9.5, fontweight='bold', color="#475569")
    np.random.seed(42)
    contact_map = np.eye(6) * 0.8 + np.random.uniform(0.1, 0.4, (6, 6))
    for r in range(6):
        for c_idx in range(6):
            alpha = contact_map[r, c_idx]
            rect = Rectangle((6.2 + c_idx * 0.25, 1.2 + r * 0.25), 0.22, 0.22,
                             facecolor="#8B5CF6", alpha=min(1.0, alpha), edgecolor="#EDE9FE", lw=0.5, zorder=3)
            ax.add_patch(rect)

    # Arrows converging to HyperGQE Residue-Level Refinement
    draw_arrow((8.2, 4.2), (9.0, 3.5))
    draw_arrow((8.2, 2.0), (9.0, 2.8))

    # Score Aggregation with Hypernetwork Refinement
    draw_box(9.0, 2.2, 2.8, 2.0, "HyperGQE Structure-", "Aware Aggregator\n(Spatial Cross-Attention\n+ Flanking Boundary Gate)",
             fc=c_hypergqe, ec=c_hypergqe_border, lw=2.0, fontsize=11, sub_fontsize=9)

    # Arrow to Score Aggregation Graph (Star Graph like Fig 1)
    draw_arrow((11.8, 3.2), (12.7, 3.2))

    # Star-graph aggregation visual (Center target residue 'V' surrounded by spatial neighbors)
    ax.text(13.6, 4.6, "Spatial Neighbor Pooling", ha='center', fontsize=9.5, fontweight='bold', color="#475569")
    center = (13.6, 3.2)
    c_center = Circle(center, 0.28, facecolor="#FDE047", edgecolor="#CA8A04", lw=1.5, zorder=4)
    ax.add_patch(c_center)
    ax.text(center[0], center[1], "V", ha='center', va='center', fontsize=11, fontweight='bold', color="#1E293B", zorder=5)

    neighbors = [('N', 0.8, 0.8, '#BAE6FD'), ('A', -0.8, 0.7, '#86EFAC'), ('E', -0.9, -0.6, '#FCA5A5'),
                 ('L', 0.0, -0.9, '#E9D5FF'), ('P', 0.8, -0.7, '#E2E8F0'), ('A', 0.9, 0.1, '#BAE6FD')]
    for n_aa, dx, dy, col in neighbors:
        n_pos = (center[0] + dx, center[1] + dy)
        c_n = Circle(n_pos, 0.2, facecolor=col, edgecolor="#64748B", lw=1.0, zorder=3)
        ax.add_patch(c_n)
        ax.text(n_pos[0], n_pos[1], n_aa, ha='center', va='center', fontsize=8.5, fontweight='bold', color="#1E293B", zorder=4)
        # Directed arrow towards center
        ax.annotate('', xy=(center[0] + dx*0.35, center[1] + dy*0.35), xytext=(n_pos[0] - dx*0.25, n_pos[1] - dy*0.25),
                    arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.2), zorder=2)

    # Arrow to Final APR Score Profile
    draw_arrow((14.8, 3.2), (15.5, 3.2))

    # Final Output: APR Score Profile (Bar plot matching Fig 1)
    ax.text(17.0, 5.1, "Residue APR Profile", ha='center', fontsize=11, fontweight='bold', color="#1E293B")
    
    # Draw mini bar plot axes
    ax.plot([15.6, 18.4], [1.5, 1.5], color="#1E293B", lw=1.5, zorder=3)
    ax.plot([15.6, 15.6], [1.5, 4.6], color="#1E293B", lw=1.5, zorder=3)

    # Realistic APR profile bars (nucleation peak in the center)
    profile_heights = [0.4, 0.6, 1.2, 2.1, 2.7, 2.9, 2.5, 1.6, 0.8, 0.5, 0.3, 0.6, 0.2]
    threshold_y = 1.5 + 1.4
    ax.plot([15.6, 18.4], [threshold_y, threshold_y], color="#EF4444", linestyle=":", lw=1.2, zorder=4)
    ax.text(18.3, threshold_y + 0.15, "Threshold", ha='right', fontsize=7.5, color="#EF4444", fontweight='bold')

    for idx, h in enumerate(profile_heights):
        bx = 15.8 + idx * 0.19
        bar_col = "#F87171" if h >= 1.4 else "#93C5FD"
        bar_rect = Rectangle((bx, 1.5), 0.14, h, facecolor=bar_col, edgecolor="#64748B", lw=0.6, zorder=3)
        ax.add_patch(bar_rect)

    # Sequence label at bottom of bar plot
    seq_labels = "E G I G N V A V A G E L P"
    ax.text(17.0, 1.15, seq_labels, ha='center', fontsize=7.5, fontfamily='monospace', color="#334155", zorder=3)
    ax.text(17.0, 0.8, "Predicted Aggregation-Prone Region (APR)", ha='center', fontsize=8,
            fontweight='bold', color="#DC2626", zorder=3)

    # -------------------------------------------------------------
    # Figure Caption Box (Bottom-left journal style matching Fig 1)
    # -------------------------------------------------------------
    fig_title = "FIGURE 1 | Schematic of the HyperAggNet framework."
    fig_desc = (
        "It comprises two main synergistic submodules: (Top) HyperAPNet for amyloid peptide classification, "
        "integrating frozen ESM-2 evolutionary representations, physicochemical AAindex scales, and our novel "
        "HyperGQE (Hypernetwork-Guided Grouped Query Attention) core which achieves a 75% KV memory reduction. "
        "(Bottom) HyperAPRNet for residue-level aggregation-prone region (APR) identification, combining sliding-window "
        "amyloid scores with AlphaFold2 3D structural relative solvent accessibility (RSA) and spatial neighbor attention "
        "to deliver calibrated, contiguous APR profiles with minimized boundary localization error."
    )
    plt.figtext(0.04, 0.015, f"{fig_title} {fig_desc}", wrap=True, horizontalalignment='left',
               fontsize=9.5, style='italic', color="#334155")

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)

    # Save high-res PNG and PDF
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_png}")
    print(f"Saved: {output_pdf}")

if __name__ == "__main__":
    png_path = r"C:\Users\YADKI ZAHID AHMED\Desktop\biochem\hyperaggnet\results\figures\fig1_architecture_diagram.png"
    pdf_path = r"C:\Users\YADKI ZAHID AHMED\Desktop\biochem\hyperaggnet\results\figures\fig1_architecture_diagram.pdf"
    create_hyperaggnet_architecture_figure(png_path, pdf_path)
