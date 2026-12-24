"""Build the completed 48" x 48" 2027 IPEIA Student Poster directly on the official IPEIA PPTX template.

Designed specifically for IPEIA pressure-equipment integrity engineers, API 570 inspectors, and
academic reviewers:
  - Preserves official 48"x48" template geometry, master IPEIA logo, navy divider, UBC top-right logo,
    3-column (16" / 14" / 16") layout, Bold Arial 32 pt Small Caps headers, justified Arial body text,
    framed <=400-word Abstract box, and official author block typography.
  - Natural 3-column conference reading order:
      Left:   Introduction & Industry Need -> Methodology -> Automated API 570 / 579-1 Visual Output
      Center: Author Block -> Plain-English Abstract -> 4 KPI Callout Badges -> 24-Model Factorial Results
      Right:  Confidence Calibration & Failure Audit -> Offline Tablet CPU Speed -> Conclusions & Limitations -> Acknowledgments, References & QR Code
  - Uses dedicated poster-scale, 5-foot-readable 300 DPI figures in `outputs/figures/poster/`
    generated consistently from `SegFormer MiT-B1` and verified factorial JSON/CSV outputs.

Outputs:
  - poster/IPEIA_2027_STPT1076_Poster.pptx
  - assets/github_qr_code.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import qrcode
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


DEFAULT_TEMPLATE_SRC = Path("poster/IPEIA_Poster_Template.pptx")
REPO_URL = "https://github.com/MANKANWAR/ipeia-2027-pipeline-corrosion-cv"
POSTER_FIG_DIR = Path("outputs/figures/poster")

# Official UBC / IPEIA aligned palette
NAVY = RGBColor(0x00, 0x21, 0x45)       # UBC Primary Navy (matches IPEIA divider)
DARK_TEXT = RGBColor(0x18, 0x20, 0x28)
MUTED_TEXT = RGBColor(0x4A, 0x55, 0x68)
BORDER_GRAY = RGBColor(0xC8, 0xD2, 0xDC)
BORDER_BLACK = RGBColor(0x22, 0x22, 0x22)
PANEL_BG = RGBColor(0xFF, 0xFF, 0xFF)
AUTHOR_BG = RGBColor(0xED, 0xF4, 0xEA)  # Preserves official template subtle sage tint
HIGHLIGHT_BG = RGBColor(0xE8, 0xF8, 0xF2)
ROW_ALT_BG = RGBColor(0xF5, 0xF7, 0xFA)
ACCENT_TEAL = RGBColor(0x0E, 0x6E, 0x5A)
ACCENT_BLUE = RGBColor(0x1F, 0x61, 0x8D)
ACCENT_AMBER = RGBColor(0xB7, 0x79, 0x1F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_small_caps(run) -> None:
    """Apply true PowerPoint DrawingML small-caps attribute (`cap='small'`)."""
    run._r.get_or_add_rPr().set("cap", "small")


def generate_qr(url: str, out_path: Path) -> Path:
    qr = qrcode.QRCode(version=2, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=14, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#002145", back_color="white")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def add_bordered_panel(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_rgb: RGBColor = PANEL_BG,
    border_rgb: RGBColor = BORDER_GRAY,
    border_pt: float = 1.25,
):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb
    sh.line.width = Pt(border_pt)
    sh.shadow.inherit = False
    return sh


def add_kpi_tile(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    accent_rgb: RGBColor,
    big_num: str,
    label_line1: str,
    label_line2: str,
) -> None:
    """Add a crisp rounded one-glance KPI badge."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.08
    card.fill.solid()
    card.fill.fore_color.rgb = accent_rgb
    card.line.color.rgb = accent_rgb
    card.line.width = Pt(1.0)
    card.shadow.inherit = False

    tb = slide.shapes.add_textbox(Inches(left + 0.06), Inches(top + 0.05), Inches(width - 0.12), Inches(height - 0.10))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(2)
    r1 = p1.add_run()
    r1.text = big_num
    r1.font.name = "Arial"
    r1.font.size = Pt(34)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(1)
    r2 = p2.add_run()
    r2.text = label_line1
    r2.font.name = "Arial"
    r2.font.size = Pt(19.5)
    r2.font.bold = True
    r2.font.color.rgb = WHITE

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = label_line2
    r3.font.name = "Arial"
    r3.font.size = Pt(16.5)
    r3.font.color.rgb = RGBColor(0xE2, 0xEE, 0xF8)


def add_header(slide, left: float, top: float, width: float, text: str, font_pt: float = 32.0):
    """Official IPEIA section header: Bold Arial 32 pt Small Caps + crisp navy accent underline."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.68))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    r.font.name = "Arial"
    r.font.size = Pt(font_pt)
    r.font.bold = True
    r.font.color.rgb = NAVY
    set_small_caps(r)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.64), Inches(width), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    return tb


def add_body_paragraphs(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    paragraphs: list[list[tuple]],
    font_pt: float = 28.0,
    align=PP_ALIGN.JUSTIFY,
    space_after_pt: float = 10.0,
    line_spacing: float = 1.10,
):
    """Add formatted Arial body text with rich inline bold/italic runs."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)

    for idx, runs in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after_pt)
        p.line_spacing = line_spacing
        for run_spec in runs:
            txt, is_bold, is_italic, col = run_spec[:4]
            r = p.add_run()
            r.text = txt
            r.font.name = "Arial"
            r.font.size = Pt(font_pt)
            r.font.bold = is_bold
            r.font.italic = is_italic
            r.font.color.rgb = col or DARK_TEXT
    return tb


def add_picture_native_width(slide, img_path: Path, left: float, top: float, width: float) -> float:
    """Insert an image preserving exact aspect ratio and return its height in inches."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    h_in = width * (h_px / float(w_px))
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(width), height=Inches(h_in))
    return h_in


def add_caption(slide, left: float, top: float, width: float, text: str, font_pt: float = 19.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.line_spacing = 1.08
    r = p.add_run()
    r.text = text
    r.font.name = "Arial"
    r.font.size = Pt(font_pt)
    r.font.italic = True
    r.font.color.rgb = MUTED_TEXT
    return tb


def set_cell_margins_and_border(cell, border_hex: str = "C8D2DC") -> None:
    cell.margin_left = Inches(0.07)
    cell.margin_right = Inches(0.07)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(old)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", "9525")
        solid = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", border_hex)
        solid.append(srgb)
        ln.append(solid)
        tcPr.append(ln)


def build_poster(
    template_src: Path = DEFAULT_TEMPLATE_SRC,
    out_pptx: Path = Path("poster/IPEIA_2027_STPT1076_Poster.pptx"),
) -> None:
    if not template_src.exists():
        raise FileNotFoundError(
            f"Official IPEIA template not found at {template_src}. "
            "Pass --template /path/to/IPEIA_Poster_Template.pptx"
        )

    qr_path = generate_qr(REPO_URL, Path("assets/github_qr_code.png"))
    ubc_logo = Path("assets/ubc_logo.png")
    assert ubc_logo.exists(), "Missing assets/ubc_logo.png"
    for fn in (
        "poster_fig1_pipeline.png",
        "poster_fig2_visual_output.png",
        "poster_fig3_factorial.png",
        "poster_fig4_calibration.png",
        "poster_fig5_edge_speed.png",
    ):
        assert (POSTER_FIG_DIR / fn).exists(), f"Missing {POSTER_FIG_DIR / fn}. Run src/build_poster_figures.py first."

    # Load official 48"x48" IPEIA template (preserving master IPEIA logo & navy divider rule)
    prs = Presentation(str(template_src))
    slide = prs.slides[0]

    for sh in list(slide.shapes):
        if sh.name == "Rounded Rectangle 14":
            continue
        sp = sh._element
        sp.getparent().remove(sp)

    # =========================================================================
    # TOP BANNER ZONE (y = 0.00" .. 9.33")
    # =========================================================================
    ubc_w = 13.00
    ubc_h = add_picture_native_width(slide, ubc_logo, left=34.35, top=0.90, width=ubc_w)

    tb_tag = slide.shapes.add_textbox(Inches(34.35), Inches(0.95 + ubc_h + 0.15), Inches(13.00), Inches(0.65))
    tf_tag = tb_tag.text_frame
    tf_tag.word_wrap = True
    p_tag = tf_tag.paragraphs[0]
    p_tag.alignment = PP_ALIGN.RIGHT
    r_tag = p_tag.add_run()
    r_tag.text = "2027 IPEIA Student Poster Track  •  Submission ID: STPT-1076"
    r_tag.font.name = "Arial"
    r_tag.font.size = Pt(24)
    r_tag.font.bold = True
    r_tag.font.color.rgb = MUTED_TEXT

    # Centered 2-line Bold Small Caps Title (dead center x=24.00", zero logo collision)
    tb_title = slide.shapes.add_textbox(Inches(8.00), Inches(4.70), Inches(32.00), Inches(4.35))
    tf_title = tb_title.text_frame
    tf_title.word_wrap = True
    tf_title.vertical_anchor = MSO_ANCHOR.MIDDLE
    title_lines = [
        "Automated External Pipeline Corrosion Screening",
        "& API 570 / API 579-1 Spatial Quantification",
    ]
    for li, line_txt in enumerate(title_lines):
        p_t = tf_title.paragraphs[0] if li == 0 else tf_title.add_paragraph()
        p_t.alignment = PP_ALIGN.CENTER
        p_t.line_spacing = 1.08
        if li == 0:
            p_t.space_after = Pt(6)
        r_t = p_t.add_run()
        r_t.text = line_txt
        r_t.font.name = "Arial"
        r_t.font.size = Pt(76)
        r_t.font.bold = True
        r_t.font.color.rgb = NAVY
        set_small_caps(r_t)

    # =========================================================================
    # THREE OFFICIAL COLUMN FRAMES (16" Left | 14" Center | 16" Right)
    # =========================================================================
    add_bordered_panel(slide, left=0.50, top=10.05, width=16.00, height=37.25, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)
    add_bordered_panel(slide, left=17.00, top=10.05, width=14.00, height=4.20, fill_rgb=AUTHOR_BG, border_rgb=BORDER_GRAY, border_pt=1.25)
    add_bordered_panel(slide, left=17.00, top=14.65, width=14.00, height=10.10, fill_rgb=PANEL_BG, border_rgb=BORDER_BLACK, border_pt=1.75)
    add_bordered_panel(slide, left=17.00, top=25.15, width=14.00, height=22.15, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)
    add_bordered_panel(slide, left=31.50, top=10.05, width=16.00, height=37.25, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)

    # =========================================================================
    # CENTER TOP: OFFICIAL AUTHOR BOX
    # =========================================================================
    tb_auth = slide.shapes.add_textbox(Inches(17.20), Inches(10.20), Inches(13.60), Inches(3.90))
    tf_a = tb_auth.text_frame
    tf_a.word_wrap = True
    tf_a.vertical_anchor = MSO_ANCHOR.MIDDLE

    for idx_a, (txt_a, sz_a, b_a, it_a, col_a, sp_a) in enumerate([
        ("Mankanwar Singh", 44, True, False, NAVY, 8),
        ("Faculty of Applied Science", 40, False, True, DARK_TEXT, 2),
        ("University of British Columbia", 40, False, True, DARK_TEXT, 8),
        ("smankanwar0@gmail.com", 30, False, False, MUTED_TEXT, 0),
    ]):
        pa = tf_a.paragraphs[0] if idx_a == 0 else tf_a.add_paragraph()
        pa.alignment = PP_ALIGN.CENTER
        pa.space_after = Pt(sp_a)
        ra = pa.add_run()
        ra.text = txt_a
        ra.font.name = "Arial"
        ra.font.size = Pt(sz_a)
        ra.font.bold = b_a
        ra.font.italic = it_a
        ra.font.color.rgb = col_a

    # =========================================================================
    # CENTER MIDDLE: PLAIN-ENGLISH ABSTRACT (<=400 words, every term defined)
    # =========================================================================
    add_header(slide, left=17.40, top=14.92, width=13.20, text="Abstract")
    abstract_paras = [
        [
            ("External corrosion and protective coating breakdown threaten carbon-steel piping integrity, yet routine ", False, False, None),
            ("API 570", True, False, NAVY),
            (" and ", False, False, None),
            ("ASTM D610", True, False, NAVY),
            (" visual grading remains subjective under pipe shadows, flash glare, and uncalibrated sizing. We present an offline, uncertainty-aware computer vision screening system evaluated on 440 annotated steel images (Virginia Tech) and ", False, False, None),
            ("105 unseen industrial plant photos", True, False, None),
            (" (Ostrava) tested strictly without retraining.", False, False, None),
        ],
        [
            ("Two methodological audits guide field design. First, standard random splitting leaked ", False, False, None),
            ("36/66 test frames", True, False, None),
            (" from training inspection sessions, inflating segmentation accuracy (mean Intersection-over-Union, mIoU) by ", False, False, None),
            ("+1.01 to +2.26 percentage points", True, False, ACCENT_TEAL),
            ("; we enforce a zero-leakage session-grouped split. Second, a controlled ", False, False, None),
            ("24-model comparison", True, False, NAVY),
            (" across three seeds proves (", False, False, None),
            ("16/16 Holm-adjusted wins", True, False, NAVY),
            (") that a lightweight 3-channel Vision Transformer (", False, False, None),
            ("SegFormer MiT-B1", True, False, ACCENT_TEAL),
            (") trained with simulated shadows and glare (", False, False, None),
            ("+PhysAug", True, False, ACCENT_TEAL),
            (") outperforms heavier convolutional networks and 6-channel preprocessing across lighting stress, unseen corruptions, and external plants (", False, False, None),
            ("81.4% Dice", True, False, None),
            ("). Confidence calibration cuts probability error ", False, False, None),
            ("70.5%", True, False, None),
            (", uncertain-frame deferral reaches ", False, False, None),
            ("98–100% triage safety", True, False, None),
            (", and offline CPU execution runs at ", False, False, None),
            ("10.4 FPS (95.8 ms)", True, False, ACCENT_TEAL),
            (" with ArUco metric sizing and API 579-1 flaw envelopes.", False, False, None),
        ],
    ]
    abstract_words = sum(len("".join(seg[0] for seg in para).split()) for para in abstract_paras)
    assert abstract_words <= 400, f"Abstract exceeds 400-word IPEIA limit: {abstract_words}"
    add_body_paragraphs(
        slide, left=17.40, top=15.74, width=13.20, height=8.85,
        paragraphs=abstract_paras, font_pt=26.5, space_after_pt=10.0, line_spacing=1.08,
    )

    # =========================================================================
    # COLUMN 1 (LEFT): PROBLEM -> METHODOLOGY -> AUTOMATED VISUAL PROOF
    # =========================================================================
    lx, lw = 0.90, 15.20
    add_header(slide, left=lx, top=10.35, width=lw, text="Introduction & Industry Need")
    intro_paras = [
        [
            ("Under ", False, False, None),
            ("API 570 (5th Ed.)", True, False, NAVY),
            (", external visual inspection serves as the frontline screening gate before scheduling Ultrasonic Testing (UT) thickness grids and ", False, False, None),
            ("API 579-1 / ASME FFS-1", True, False, NAVY),
            (" Fitness-for-Service evaluations. Despite ASME BPVC Sec. V Art. 9 distance (≤600 mm) and lighting (≥1000 lux) rules, manual ", False, False, None),
            ("ASTM D610", True, False, None),
            (" area grading varies widely under underside pipe shadows and specular glare.", False, False, None),
        ],
        [
            ("Most published corrosion AI studies omit session-leakage audits, confound image preprocessing with unequal training augmentation, skip unseen camera corruptions, fail silently without confidence warnings, and lack metric scaling or offline tablet speed. This work resolves all six gaps in one open visual NDE tool.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=lx, top=11.16, width=lw, height=5.55,
        paragraphs=intro_paras, font_pt=27.5, space_after_pt=9.0, line_spacing=1.09,
    )

    add_header(slide, left=lx, top=16.95, width=lw, text="End-to-End Methodology")
    h_fig1 = add_picture_native_width(slide, POSTER_FIG_DIR / "poster_fig1_pipeline.png", left=lx, top=17.80, width=lw)
    add_caption(
        slide, left=lx, top=17.80 + h_fig1 + 0.05, width=lw,
        text="Fig. 1. Four-stage calibrated visual NDE pipeline combining training-time glare/shadow simulation (+PhysAug), offline CPU ONNX SegFormer, human deferral, and API 570 / API 579-1 reporting.",
    )

    meth_y = 17.80 + h_fig1 + 0.72
    meth_paras = [
        [
            ("• Zero-Leakage Session Grouping: ", True, False, NAVY),
            ("Grouping consecutive Virginia Tech steel photos (440 frames) by resolution and visual similarity yields ", False, False, None),
            ("201 disjoint sessions", True, False, None),
            (" (312 train / 64 val / 64 test, zero shared sessions) across Intact (75.7%), Coating Degradation (12.9%), and Active Rust (11.4%).", False, False, None),
        ],
        [
            ("• Controlled 24-Model Factorial: ", True, False, NAVY),
            ("Decouples architecture (", False, False, None),
            ("SegFormer MiT-B1", True, False, ACCENT_TEAL),
            (" 13.7M vs. ", False, False, None),
            ("ResNet34 U-Net", True, False, None),
            (" 24.4M), 6-channel color-space gating, and training-time shadow/glare simulation (", False, False, None),
            ("+PhysAug", True, False, ACCENT_TEAL),
            (") across 3 seeds on identical GPU hardware.", False, False, None),
        ],
        [
            ("• Stress & Zero-Shot Plant Validation: ", True, False, NAVY),
            ("Tested under 4 ASME Sec. V lighting stresses, 5 unseen corruptions (defocus, JPEG, cool LED cast, steam haze, noise), and ", False, False, None),
            ("105 unseen industrial plant photos", True, False, None),
            (" (Ostrava) with Holm-Bonferroni statistics.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=lx, top=meth_y, width=lw, height=7.45,
        paragraphs=meth_paras, font_pt=26.5, space_after_pt=8.0, line_spacing=1.07,
    )

    add_header(slide, left=lx, top=31.70, width=lw, text="Automated API 570 / API 579-1 Output")
    h_fig2 = add_picture_native_width(slide, POSTER_FIG_DIR / "poster_fig2_visual_output.png", left=lx, top=32.54, width=lw)
    add_caption(
        slide, left=lx, top=32.54 + h_fig2 + 0.06, width=lw,
        text="Fig. 2. Live SegFormer MiT-B1 screening sheet showing automatic 25 mm ArUco metric scaling (<0.01% synthetic error), 3-class corrosion mask, merged API 579-1 Local Thin Area (LTA) envelope, and boundary uncertainty.",
    )

    vis_y = 32.54 + h_fig2 + 0.78
    vis_paras = [
        [
            ("Placing a printed ", False, False, None),
            ("25 mm magnetic ArUco card", True, False, NAVY),
            (" in the photo sets exact millimeter scale automatically. The pipeline masks non-steel backgrounds for ASTM D610 grading, adjusts area for cylindrical pipe curvature, and merges interacting defects via exact edge-to-edge ", False, False, None),
            ("API 579-1 LTA spacing rules", True, False, ACCENT_TEAL),
            (" (795 interacting pairs detected across 58/66 test frames).", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=lx, top=vis_y, width=lw, height=5.00,
        paragraphs=vis_paras, font_pt=26.5, space_after_pt=6.0, line_spacing=1.08,
    )

    # =========================================================================
    # COLUMN 2 BOTTOM: 4 KPI CALLOUT BADGES + 24-MODEL FACTORIAL RESULTS
    # =========================================================================
    cx, cw = 17.35, 13.30

    # One-glance 4-Tile KPI Strip (3-second visual hook for passing judges!)
    gap_k = 0.18
    tile_w = (cw - 3 * gap_k) / 4.0
    kpi_specs = [
        (NAVY, "0%", "Session Leakage", "201 Disjoint Groups"),
        (ACCENT_TEAL, "16 / 16", "Wins vs. CNNs", "Holm p ≤ 0.017"),
        (ACCENT_AMBER, "98–100%", "Safe Triage", "−70.5% Calib. Error"),
        (ACCENT_BLUE, "10.4 FPS", "Offline CPU", "95.8 ms • 26 MiB"),
    ]
    for ki, (k_col, k_num, k_l1, k_l2) in enumerate(kpi_specs):
        add_kpi_tile(slide, left=cx + ki * (tile_w + gap_k), top=25.45, width=tile_w, height=1.68, accent_rgb=k_col, big_num=k_num, label_line1=k_l1, label_line2=k_l2)

    add_header(slide, left=cx, top=27.42, width=cw, text="Results: 24-Model Factorial")
    h_fig3 = add_picture_native_width(slide, POSTER_FIG_DIR / "poster_fig3_factorial.png", left=cx, top=28.25, width=cw)
    add_caption(
        slide, left=cx, top=28.25 + h_fig3 + 0.05, width=cw,
        text="Fig. 3. (a) Zero-leakage 24-model comparison (3 seeds, Mean ± SD) across clean, stress, unseen corruptions, and external plants; (b) artificial mIoU inflation uncovered in standard random splitting.",
    )

    # Unambiguous Native PowerPoint Table (explicit metric names in EVERY column header!)
    tbl_top = 28.25 + h_fig3 + 0.80
    rows_data = [
        ["Model (3 Seeds, Mean ± SD)", "Clean\nmIoU", "Stress\nmIoU", "Unseen\nmIoU", "Plant\nDice*", "CPU\nms"],
        ["SegFormer 3-Ch (+PhysAug)", "0.666±.004", "0.625±.007", "0.608±.003", "0.814±.022", "95.8"],
        ["SegFormer 3-Ch (No Aug)", "0.668±.011", "0.614±.013", "0.598±.003", "0.821±.019", "95.8"],
        ["CorrFusion-Former 6-Ch (+Aug)", "0.656±.014", "0.602±.022", "0.585±.004", "0.795±.049", "119.3"],
        ["ResNet34 U-Net 3-Ch (No Aug)", "0.657±.004", "0.586±.011", "0.550±.013", "0.727±.006", "139.8"],
        ["CorrFusion-Net 6-Ch (+Aug)", "0.645±.007", "0.587±.011", "0.559±.016", "0.744±.043", "190.0"],
    ]
    tbl_h = 4.35
    tbl_shape = slide.shapes.add_table(len(rows_data), 6, Inches(cx), Inches(tbl_top), Inches(cw), Inches(tbl_h))
    tbl = tbl_shape.table
    col_ws = [4.75, 1.82, 1.82, 1.82, 1.82, 1.27]
    for ci, w_in in enumerate(col_ws):
        tbl.columns[ci].width = Inches(w_in)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            set_cell_margins_and_border(cell)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = NAVY
            elif ri == 1:
                cell.fill.fore_color.rgb = HIGHLIGHT_BG
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = ROW_ALT_BG
            else:
                cell.fill.fore_color.rgb = PANEL_BG

            lines = val.split("\n")
            for li_c, l_txt in enumerate(lines):
                p = cell.text_frame.paragraphs[0] if li_c == 0 else cell.text_frame.add_paragraph()
                p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = l_txt
                r.font.name = "Arial"
                r.font.size = Pt(18.0 if ri > 0 else 18.5)
                r.font.bold = (ri == 0) or (ri == 1) or (ri == 2 and ci in (1, 4, 5))
                r.font.color.rgb = WHITE if ri == 0 else (ACCENT_TEAL if ri == 1 else DARK_TEXT)

    # Clear 1-line table footnote defining every column metric unambiguously
    add_caption(
        slide, left=cx, top=tbl_top + tbl_h + 0.05, width=cw,
        text="*Clean, Stress (4 ASME Sec. V cond.), & Unseen (5 corruptions) = 3-class mIoU (n=64); Plant = zero-shot Ostrava binary Corrosion Dice (n=105).",
        font_pt=17.2,
    )

    res_y = tbl_top + tbl_h + 0.78
    p_h = [("Holm ", False, False, None), ("p", False, True, None)]
    res_paras = [
        [
            ("• 16/16 Wins Over Heavier CNNs: ", True, False, NAVY),
            ("44%-smaller ", False, False, None),
            ("SegFormer + PhysAug", True, False, ACCENT_TEAL),
            (" (13.7M) beats all four 24.4M CNN cells on Clean (", False, False, None),
            *p_h, (" ≤ 0.015), Stress (≤ 1.5×10⁻⁷), Unseen Corruptions (≤ 1.8×10⁻⁹), and Ostrava plants (≤ 0.017; area ", False, False, None),
            ("R", False, True, None), ("² = 0.70 vs. 0.32–0.43).", False, False, None),
        ],
        [
            ("• Training Physics Beats Test Preprocessing: ", True, False, NAVY),
            ("Simulating glare and shadows in training boosts unseen corruptions (+1.01 pp, ", False, False, None),
            *p_h, (" = 0.036; steam haze +2.88 pp), while 6-ch color gating hurts stress (", False, False, None),
            *p_h, (" = 0.0008) and Ostrava (", False, False, None),
            *p_h, (" < 10⁻⁵).", False, False, None),
        ],
        [
            ("• CNN Interaction Still Trails: ", True, False, NAVY),
            ("Color gating modestly aids local CNNs (+2.48 pp stress), yet every CNN trails 3-ch SegFormer by 3.8–7.0 pp across all suites.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=cx, top=res_y, width=cw, height=7.40,
        paragraphs=res_paras, font_pt=25.5, space_after_pt=8.0, line_spacing=1.07,
    )

    # =========================================================================
    # COLUMN 3 (RIGHT): CALIBRATION & FAILURES -> OFFLINE SPEED -> CONCLUSIONS & REFS
    # =========================================================================
    rx, rw = 31.90, 15.20
    add_header(slide, left=rx, top=10.35, width=rw, text="Calibration, Safe Deferral & Audit")
    h_fig4 = add_picture_native_width(slide, POSTER_FIG_DIR / "poster_fig4_calibration.png", left=rx, top=11.18, width=rw)
    add_caption(
        slide, left=rx, top=11.18 + h_fig4 + 0.05, width=rw,
        text="Fig. 4. SegFormer MiT-B1 calibration & deferral: (a) Temperature Scaling (T=1.84) aligns predicted confidence with pixel accuracy (ECE −70.5% on grouped factorial); (b) deferring uncertain frames lifts no-undercall safety to 98.1–100%.",
    )

    cal_y = 11.18 + h_fig4 + 0.78
    cal_paras = [
        [
            ("• Fail-Safe Human-in-the-Loop Triage: ", True, False, NAVY),
            ("Rather than failing silently on ambiguous steel photos, calibrated 4-view uncertainty routes the top 20–30% most uncertain frames to an API 570 inspector, lifting automated no-undercall visual-triage safety to ", False, False, None),
            ("98.1–100.0%", True, False, ACCENT_TEAL),
            (" (zero missed severe priorities).", False, False, None),
        ],
        [
            ("• Honest Worst-Case Failure Audit: ", True, False, NAVY),
            ("Inspecting the 4 lowest-Dice Virginia Tech and Ostrava frames proves every worst error is a ", False, False, None),
            ("conservative over-call", True, False, ACCENT_TEAL),
            (" (patina, rust-stained concrete, brown wood, stained paint)—never a silent miss of active pits. Boundary uncertainty tracks error (", False, False, None),
            ("r", False, True, NAVY), (" = 0.61", True, False, NAVY),
            ("), flagging the worst Virginia Tech (85th percentile) and Ostrava (98th percentile) cases.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=rx, top=cal_y, width=rw, height=6.20,
        paragraphs=cal_paras, font_pt=26.0, space_after_pt=8.0, line_spacing=1.08,
    )

    edge_top = 23.60
    add_header(slide, left=rx, top=edge_top, width=rw, text="Offline Laptop & Tablet CPU Speed")
    h_fig5 = add_picture_native_width(slide, POSTER_FIG_DIR / "poster_fig5_edge_speed.png", left=rx, top=edge_top + 0.84, width=rw)
    add_caption(
        slide, left=rx, top=edge_top + 0.84 + h_fig5 + 0.05, width=rw,
        text="Fig. 5. ARM64 CPU-only benchmark (ONNX Runtime Opset 18, 8 threads, 512×512): 5.91× pure inference acceleration with exact FP32 accuracy parity (ΔmIoU ≤ 10⁻⁶, n=66).",
    )

    edge_y = edge_top + 0.84 + h_fig5 + 0.72
    edge_paras = [
        [
            ("Eliminating 15.8 ms color preprocessing lets ", False, False, None),
            ("3-ch SegFormer + PhysAug", True, False, ACCENT_TEAL),
            (" run completely offline on a standard laptop/tablet CPU at ", False, False, None),
            ("95.8 ms (10.4 FPS)", True, False, NAVY),
            ("—nearly ", False, False, None),
            ("2× faster", True, False, None),
            (" than 6-ch CNNs—inside a single ", False, False, None),
            ("26.4 MiB FP16", True, False, None),
            (" (or 13.5 MiB INT8) model file with a local browser interface ready for cloud-free refinery use.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=rx, top=edge_y, width=rw, height=3.65,
        paragraphs=edge_paras, font_pt=26.0, space_after_pt=6.0, line_spacing=1.08,
    )

    conc_top = 33.40
    add_header(slide, left=rx, top=conc_top, width=rw, text="Conclusions, Limitations & Next Steps")
    conc_paras = [
        [
            ("1. Audit Data Leakage First: ", True, False, NAVY),
            ("Random splits inflate corrosion AI accuracy by 1.0–2.3 pp; session-grouped splits are mandatory for honest field benchmarks.", False, False, None),
        ],
        [
            ("2. Simpler Vision Transformers Win: ", True, False, NAVY),
            ("3-ch SegFormer + PhysAug beats heavier CNNs and 6-ch gating across robustness, unseen industrial plants, and 10.4 FPS offline CPU speed.", False, False, None),
        ],
        [
            ("3. Scope & Limitations: ", True, False, NAVY),
            ("Triage metrics reflect visual mask agreement (not wall thickness); optical screening guides follow-up UT grids and cannot detect Corrosion Under Insulation (CUI) beneath intact jacketing.", False, False, None),
        ],
        [
            ("4. Next Steps: ", True, False, NAVY),
            ("Validate caliper + 25 mm ArUco + LiDAR sizing on curved refinery pipe spools paired directly with API 570 UT thickness readings.", False, False, None),
        ],
    ]
    add_body_paragraphs(
        slide, left=rx, top=conc_top + 0.80, width=rw, height=7.25,
        paragraphs=conc_paras, font_pt=25.0, space_after_pt=6.5, line_spacing=1.06,
    )

    # Bottom Right: Acknowledgments, References & Scannable GitHub QR Code
    ref_top = 41.60
    add_header(slide, left=rx, top=ref_top, width=rw, text="Acknowledgments, References & Code", font_pt=27.5)
    refs_paras = [
        [
            ("Acknowledgments: ", True, False, NAVY),
            ("Supported by the UBC Faculty of Applied Science. Open datasets courtesy of Virginia Tech (Bianchi & Hebdon) and VSB-TUO Ostrava (Frič).", False, True, DARK_TEXT),
        ],
        [
            ("[1] API 570 (5th Ed., 2024); API RP 583 (2021).  [2] API 579-1 / ASME FFS-1 (2021).  [3] ASME BPVC Sec. V Art. 9 (2025).  [4] ASTM D610-08 / AMPP SSPC-VIS 2.  [5] Bianchi & Hebdon (2021), DOI:10.7294/16624663.  [6] Frič (2024), Ostrava Plants, Zenodo 11235637.  [7] Xie et al., SegFormer, NeurIPS 2021.  [8] Guo et al., Calibration, ICML 2017.  [9] Garrido-Jurado et al., ArUco, PR 2014.", False, False, MUTED_TEXT),
        ],
    ]
    add_body_paragraphs(
        slide, left=rx, top=ref_top + 0.78, width=11.50, height=4.70,
        paragraphs=refs_paras, font_pt=18.8, align=PP_ALIGN.LEFT, space_after_pt=6.0, line_spacing=1.09,
    )

    qr_size = 3.25
    add_picture_native_width(slide, qr_path, left=rx + 11.85, top=ref_top + 0.80, width=qr_size)
    tb_qr = slide.shapes.add_textbox(Inches(rx + 11.65), Inches(ref_top + 0.80 + qr_size + 0.04), Inches(3.65), Inches(0.55))
    tf_qr = tb_qr.text_frame
    p_qr = tf_qr.paragraphs[0]
    p_qr.alignment = PP_ALIGN.CENTER
    r_qr = p_qr.add_run()
    r_qr.text = "Scan for Code & Live Demo"
    r_qr.font.name = "Arial"
    r_qr.font.size = Pt(17.5)
    r_qr.font.bold = True
    r_qr.font.color.rgb = NAVY

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"[saved] {out_pptx} ({out_pptx.stat().st_size / 1e6:.2f} MB) | Abstract words: {abstract_words}/400")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Build the 48" x 48" 2027 IPEIA Student Poster PPTX.')
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_SRC, help="Path to official IPEIA PPTX template")
    parser.add_argument("--out", type=Path, default=Path("poster/IPEIA_2027_STPT1076_Poster.pptx"), help="Output PPTX path")
    args = parser.parse_args()
    build_poster(template_src=args.template, out_pptx=args.out)
