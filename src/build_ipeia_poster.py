"""Build the completed 48" x 48" 2027 IPEIA Student Poster directly on the official IPEIA PPTX template.

Preserves the official IPEIA master logo, navy divider rule, 3-column (16" / 14" / 16") geometry,
Bold Arial 32 pt Small Caps section headers, Arial 28 pt justified body typography, Arial 44 pt
bold centered author, Arial 40 pt italic centered affiliation, and framed <=400-word Abstract box.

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

# Official UBC / IPEIA aligned palette
NAVY = RGBColor(0x00, 0x21, 0x45)       # UBC Primary Navy (matches IPEIA divider)
DARK_TEXT = RGBColor(0x18, 0x20, 0x28)
MUTED_TEXT = RGBColor(0x4A, 0x55, 0x68)
BORDER_GRAY = RGBColor(0xC8, 0xD2, 0xDC)
BORDER_BLACK = RGBColor(0x22, 0x22, 0x22)
PANEL_BG = RGBColor(0xFF, 0xFF, 0xFF)
AUTHOR_BG = RGBColor(0xED, 0xF4, 0xEA)  # Preserves official template subtle tint
HIGHLIGHT_BG = RGBColor(0xE8, 0xF8, 0xF2)
ROW_ALT_BG = RGBColor(0xF5, 0xF7, 0xFA)
ACCENT_TEAL = RGBColor(0x0E, 0x6E, 0x5A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_small_caps(run) -> None:
    """Apply true PowerPoint DrawingML small-caps attribute (`cap='small'`)."""
    run._r.get_or_add_rPr().set("cap", "small")


def set_subscript(run) -> None:
    """Apply true PowerPoint DrawingML subscript baseline (`baseline='-25000'`)."""
    run._r.get_or_add_rPr().set("baseline", "-25000")


def generate_qr(url: str, out_path: Path) -> Path:
    qr = qrcode.QRCode(version=2, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=14, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#002145", back_color="white")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def add_bordered_panel(slide, left: float, top: float, width: float, height: float, fill_rgb: RGBColor = PANEL_BG, border_rgb: RGBColor = BORDER_GRAY, border_pt: float = 1.25):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb
    sh.line.width = Pt(border_pt)
    sh.shadow.inherit = False
    return sh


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

    # Subtle accent rule beneath header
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
    line_spacing: float = 1.12,
):
    """Add formatted Arial body text with rich inline bold/italic/subscript runs."""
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
            is_sub = run_spec[4] if len(run_spec) > 4 else False
            r = p.add_run()
            r.text = txt
            r.font.name = "Arial"
            r.font.size = Pt(font_pt)
            r.font.bold = is_bold
            r.font.italic = is_italic
            r.font.color.rgb = col or DARK_TEXT
            if is_sub:
                set_subscript(r)
    return tb


def add_picture_native_width(slide, img_path: Path, left: float, top: float, width: float) -> float:
    """Insert an image preserving exact aspect ratio and return its height in inches."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    h_in = width * (h_px / float(w_px))
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(width), height=Inches(h_in))
    return h_in


def add_caption(slide, left: float, top: float, width: float, text: str, font_pt: float = 20.0):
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
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(old)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", "9525")  # 0.75 pt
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

    # Load official template (preserving exact 48"x48" size, master IPEIA logo, and navy bar)
    prs = Presentation(str(template_src))
    slide = prs.slides[0]

    # Remove all placeholder/instruction text boxes EXCEPT the official navy divider rule ('Rounded Rectangle 14')
    for sh in list(slide.shapes):
        if sh.name == "Rounded Rectangle 14":
            continue
        sp = sh._element
        sp.getparent().remove(sp)

    # =========================================================================
    # TOP BANNER ZONE (y = 0.00" .. 9.33")
    # Official IPEIA Logo is on Slide Layout at (1.00", 0.64"), size 6.78" x 6.02"
    # =========================================================================
    # Top-Right Official UBC Logo inside the designated top-right logo slot
    ubc_w = 13.00
    ubc_h = add_picture_native_width(slide, ubc_logo, left=34.35, top=0.90, width=ubc_w)

    # Subtle conference track tag tucked cleanly right under UBC logo
    tb_tag = slide.shapes.add_textbox(Inches(34.35), Inches(0.95 + ubc_h + 0.15), Inches(13.00), Inches(0.75))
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

    # Official Poster Title: Bold Arial Small Caps, TWO explicit balanced centered lines
    # Dead center on 48" poster (x = 8.00"..40.00" -> center 24.00"), clearing IPEIA logo (x<=7.78") & UBC logo (y<=3.79")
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
    # Left Column Box: x=0.50", y=10.05", w=16.00", h=37.25"
    add_bordered_panel(slide, left=0.50, top=10.05, width=16.00, height=37.25, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)

    # Center Author Box: x=17.00", y=10.05", w=14.00", h=4.20" (official pale tint)
    add_bordered_panel(slide, left=17.00, top=10.05, width=14.00, height=4.20, fill_rgb=AUTHOR_BG, border_rgb=BORDER_GRAY, border_pt=1.25)

    # Center Abstract Box: x=17.00", y=14.65", w=14.00", h=10.40" (official thin black border)
    add_bordered_panel(slide, left=17.00, top=14.65, width=14.00, height=10.40, fill_rgb=PANEL_BG, border_rgb=BORDER_BLACK, border_pt=1.75)

    # Center Text Box 2: x=17.00", y=25.45", w=14.00", h=21.85"
    add_bordered_panel(slide, left=17.00, top=25.45, width=14.00, height=21.85, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)

    # Right Column Box: x=31.50", y=10.05", w=16.00", h=37.25"
    add_bordered_panel(slide, left=31.50, top=10.05, width=16.00, height=37.25, fill_rgb=PANEL_BG, border_rgb=BORDER_GRAY, border_pt=1.5)

    # =========================================================================
    # CENTER TOP: OFFICIAL AUTHOR BOX (Arial 44 pt Bold / 40 pt Italic / Email)
    # =========================================================================
    tb_auth = slide.shapes.add_textbox(Inches(17.20), Inches(10.20), Inches(13.60), Inches(3.90))
    tf_a = tb_auth.text_frame
    tf_a.word_wrap = True
    tf_a.vertical_anchor = MSO_ANCHOR.MIDDLE

    p1 = tf_a.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(8)
    r1 = p1.add_run()
    r1.text = "Mankanwar Singh"
    r1.font.name = "Arial"
    r1.font.size = Pt(44)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = tf_a.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(2)
    r2 = p2.add_run()
    r2.text = "Faculty of Applied Science"
    r2.font.name = "Arial"
    r2.font.size = Pt(40)
    r2.font.italic = True
    r2.font.color.rgb = DARK_TEXT

    p2b = tf_a.add_paragraph()
    p2b.alignment = PP_ALIGN.CENTER
    p2b.space_after = Pt(6)
    r2b = p2b.add_run()
    r2b.text = "University of British Columbia"
    r2b.font.name = "Arial"
    r2b.font.size = Pt(40)
    r2b.font.italic = True
    r2b.font.color.rgb = DARK_TEXT

    p3 = tf_a.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(6)
    r3 = p3.add_run()
    r3.text = "smankanwar0@gmail.com"
    r3.font.name = "Arial"
    r3.font.size = Pt(30)
    r3.font.color.rgb = MUTED_TEXT

    # =========================================================================
    # CENTER MIDDLE: OFFICIAL ABSTRACT BOX (Bold Arial 32 pt Small Caps, <=400 words, 28 pt Justified)
    # =========================================================================
    add_header(slide, left=17.40, top=14.95, width=13.20, text="Abstract")
    abstract_paras = [
        [
            ("External corrosion and coating failure threaten carbon-steel piping integrity, yet routine ", False, False, None),
            ("API 570", True, False, NAVY),
            (" and ", False, False, None),
            ("ASTM D610 / SSPC-VIS 2", True, False, NAVY),
            (" visual grading suffers subjectivity under field glare, pipe shadows, and uncalibrated sizing. We present an end-to-end, offline-deployable visual NDE screening pipeline evaluated on 440 annotated carbon-steel images (Virginia Tech) and ", False, False, None),
            ("105 unseen Czech industrial plant photos", True, False, None),
            (" tested strictly zero-shot (Ostrava).", False, False, None),
        ],
        [
            ("Two rigorous methodological audits reshape deployment design. First, standard image-level splitting leaked ", False, False, None),
            ("36/66 test frames", True, False, None),
            (" across shared inspection sessions, inflating mIoU by ", False, False, None),
            ("+1.01 to +2.26 pp", True, False, ACCENT_TEAL),
            ("; we construct a zero-leakage session-grouped split (312/64/64). Second, a controlled ", False, False, None),
            ("24-model cross-family factorial", True, False, NAVY),
            (" (SegFormer MiT-B1 vs. ResNet34 U-Net × 6-ch CIELAB gating × training-time shadow/glare randomization ", False, False, None),
            ("+PhysAug", True, False, ACCENT_TEAL),
            (" × 3 seeds) proves across ", False, False, None),
            ("16/16 Holm-Bonferroni tests", True, False, NAVY),
            (" that plain 3-ch ", False, False, None),
            ("SegFormer MiT-B1 + PhysAug", True, False, ACCENT_TEAL),
            (" beats all 24.4M CNNs and 6-ch Transformer gating across stress, five unseen out-of-family corruptions, and zero-shot Ostrava (", False, False, None),
            ("0.814–0.821 Dice", True, False, None),
            ("). Temperature Scaling cuts ECE ", False, False, None),
            ("70.5%", True, False, None),
            (", visual-triage safety reaches ", False, False, None),
            ("98.3%", True, False, None),
            (" at 10.6% deferral, and ONNX Runtime executes offline on ARM64 CPU at ", False, False, None),
            ("10.4 FPS (95.8 ms)", True, False, ACCENT_TEAL),
            (" with ArUco scaling and API 579-1 LTA reports.", False, False, None),
        ],
    ]
    abstract_words = sum(len("".join(seg[0] for seg in para).split()) for para in abstract_paras)
    assert abstract_words <= 400, f"Abstract exceeds 400-word IPEIA limit: {abstract_words}"
    add_body_paragraphs(slide, left=17.40, top=15.80, width=13.20, height=9.05, paragraphs=abstract_paras, font_pt=26.5, space_after_pt=12.0, line_spacing=1.10)

    # =========================================================================
    # COLUMN 1 (LEFT): INTRODUCTION + METHODOLOGY + OFFLINE EDGE ONNX
    # =========================================================================
    lx, lw = 0.90, 15.20
    add_header(slide, left=lx, top=10.35, width=lw, text="Introduction & Motivation")
    intro_paras = [
        [
            ("Under ", False, False, None),
            ("API 570 (5th Ed.)", True, False, NAVY),
            (", external visual inspection serves as the primary screening gate before deploying Ultrasonic Testing (UT) Thickness Monitoring Locations (TMLs) and ", False, False, None),
            ("API 579-1 / ASME FFS-1", True, False, NAVY),
            (" Fitness-for-Service assessments. Despite ASME BPVC Sec. V Art. 9 geometry (≤600 mm, ≥30°) and lighting (≥1000 lux) rules, human ", False, False, None),
            ("ASTM D610", True, False, None),
            (" area grading varies widely under underside pipe shadows and specular flash glare.", False, False, None),
        ],
        [
            ("Existing corrosion AI papers rarely audit session leakage, confound preprocessing with unequal augmentation, omit unseen field corruptions, fail silently without uncertainty deferral, and lack metric ArUco scaling or GPU-free tablet verification. This work resolves all six gaps in one open pipeline.", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=lx, top=11.18, width=lw, height=5.80, paragraphs=intro_paras, font_pt=28.0, space_after_pt=10.0, line_spacing=1.10)

    add_header(slide, left=lx, top=17.25, width=lw, text="Pipeline & Rigor Methodology")
    h_fig1 = add_picture_native_width(slide, Path("outputs/figures/fig1_pipeline_architecture.png"), left=lx, top=18.12, width=lw)
    add_caption(slide, left=lx, top=18.12 + h_fig1 + 0.06, width=lw, text="Fig. 1. Four-stage calibrated offline visual NDE pipeline integrating training-time +PhysAug, CPU ONNX SegFormer MiT-B1, epistemic deferral, and ArUco / API 579-1 quantification.")

    meth_y = 18.12 + h_fig1 + 0.80
    meth_paras = [
        [
            ("• Zero-Leakage Grouped Split: ", True, False, NAVY),
            ("Grouping consecutive Virginia Tech frames by camera resolution and ImageNet embeddings (cos ≥ 0.90) yields 201 disjoint sessions (312 train / 64 val / 64 test, 0 shared sessions) across Intact (75.7%), Coating Degradation (12.9%), and Active Corrosion (11.4%).", False, False, None),
        ],
        [
            ("• 24-Model Cross-Family Factorial: ", True, False, NAVY),
            ("Decoupled encoder family (SegFormer MiT-B1 13.7M vs. ResNet34 U-Net 24.4M) × 6-ch CIELAB ", False, False, None),
            ("PhysicsChannelGate", True, False, None),
            (" × training-time shadow/glare randomization (", False, False, None),
            ("+PhysAug", True, False, ACCENT_TEAL),
            (") across 3 seeds (42, 137, 2027) on identical Tesla T4 CUDA hardware.", False, False, None),
        ],
        [
            ("• Dual Stress + Zero-Shot Validation: ", True, False, NAVY),
            ("Evaluated on 4 ASME Sec. V stresses, 5 unseen out-of-family corruptions (defocus, JPEG Q=18, cool LED WB cast, refinery steam haze, ISO noise), and 105 unseen Ostrava plant photos with Holm-Bonferroni correction.", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=lx, top=meth_y, width=lw, height=7.75, paragraphs=meth_paras, font_pt=27.5, space_after_pt=9.0, line_spacing=1.08)

    add_header(slide, left=lx, top=33.25, width=lw, text="Offline CPU ONNX Edge Deployment")
    h_fig9 = add_picture_native_width(slide, Path("outputs/figures/fig9_edge_onnx_deployment.png"), left=lx, top=34.10, width=lw)
    add_caption(slide, left=lx, top=34.10 + h_fig9 + 0.06, width=lw, text="Fig. 2. ARM64 CPU-only ONNX Runtime benchmark (Opset 18, 8 threads, 512×512): 5.91× Vision Transformer acceleration and exact FP32 accuracy parity (ΔmIoU ≤ 10⁻⁶, n=66).")

    onnx_y = 34.10 + h_fig9 + 0.78
    onnx_paras = [
        [
            ("Eliminating 15.8 ms CPU CLAHE preprocessing lets 3-ch ", False, False, None),
            ("SegFormer MiT-B1 + PhysAug", True, False, ACCENT_TEAL),
            (" execute offline at ", False, False, None),
            ("91.2 ms (95.8 ms / 10.4 FPS end-to-end)", True, False, NAVY),
            ("—1.98× faster than 6-ch CorrFusion-Net (190.0 ms)—inside a single ", False, False, None),
            ("26.4 MiB FP16", True, False, None),
            (" or ", False, False, None),
            ("13.5 MiB INT8", True, False, None),
            (" file (only −0.0003 mIoU drop; MobileNetV2 drops −2.69 pp in INT8). Live offline web console: ", False, False, None),
            ("app/inspector_demo.py", True, False, NAVY),
            (".", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=lx, top=onnx_y, width=lw, height=6.40, paragraphs=onnx_paras, font_pt=27.5, space_after_pt=8.0, line_spacing=1.09)

    # =========================================================================
    # COLUMN 2 BOTTOM (TEXT BOX 2): 24-MODEL FACTORIAL RESULTS & TABLE
    # =========================================================================
    cx, cw = 17.35, 13.30
    add_header(slide, left=cx, top=25.75, width=cw, text="Results: 24-Model Factorial")
    h_fig10 = add_picture_native_width(slide, Path("outputs/figures/fig10_factorial_and_leakage_rigor.png"), left=cx, top=26.60, width=cw)
    add_caption(slide, left=cx, top=26.60 + h_fig10 + 0.06, width=cw, text="Fig. 3. (a) Session-leakage audit (+1.01–2.26 pp inflation); (b) 24-model zero-leakage factorial (3 seeds, Mean ± SD); (c) 5 unseen out-of-family corruptions (ViT vs. CNN).")

    # Styled native PowerPoint table (6 rows x 6 cols)
    tbl_top = 26.60 + h_fig10 + 1.02
    rows_data = [
        ["Model Cell (3 Seeds)", "Clean", "Stress", "OOF", "Ostrava", "CPU ms"],
        ["SegFormer 3-Ch (No Aug)", "0.668±.011", "0.614±.013", "0.598±.003", "0.821±.019", "95.8"],
        ["SegFormer 3-Ch (+PhysAug)", "0.666±.004", "0.625±.007", "0.608±.003", "0.814±.022", "95.8"],
        ["CorrFusion-Former (+Aug)", "0.656±.014", "0.602±.022", "0.585±.004", "0.795±.049", "119.3"],
        ["ResNet34 U-Net (No Aug)", "0.657±.004", "0.586±.011", "0.550±.013", "0.727±.006", "139.8"],
        ["CorrFusion-Net (+Aug)", "0.645±.007", "0.587±.011", "0.559±.016", "0.744±.043", "190.0"],
    ]
    tbl_shape = slide.shapes.add_table(len(rows_data), 6, Inches(cx), Inches(tbl_top), Inches(cw), Inches(4.55))
    tbl = tbl_shape.table
    col_ws = [4.55, 1.85, 1.85, 1.85, 1.85, 1.35]
    for ci, w_in in enumerate(col_ws):
        tbl.columns[ci].width = Inches(w_in)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            set_cell_margins_and_border(cell)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = NAVY
            elif ri == 2:
                cell.fill.fore_color.rgb = HIGHLIGHT_BG
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = ROW_ALT_BG
            else:
                cell.fill.fore_color.rgb = PANEL_BG

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Arial"
            r.font.size = Pt(18.5 if ri > 0 else 19.5)
            r.font.bold = (ri == 0) or (ri == 2) or (ri == 1 and ci in (1, 4, 5))
            r.font.color.rgb = WHITE if ri == 0 else (ACCENT_TEAL if ri == 2 else DARK_TEXT)

    res_y = tbl_top + 4.82
    p_h = [("Holm ", False, False, None), ("p", False, True, None)]
    res_paras = [
        [
            ("• 16/16 Cross-Family Wins: ", True, False, NAVY),
            ("44%-smaller ", False, False, None),
            ("SegFormer 3-Ch + PhysAug", True, False, ACCENT_TEAL),
            (" significantly beats all four 24.4M CNN cells on Clean (", False, False, None),
            *p_h,
            (" ≤ 0.015), Stress (", False, False, None),
            *p_h,
            (" ≤ 1.5×10⁻⁷), OOF (", False, False, None),
            *p_h,
            (" ≤ 1.8×10⁻⁹), and Ostrava (", False, False, None),
            *p_h,
            (" ≤ 0.017, ", False, False, None),
            ("R", False, True, None),
            ("² = 0.701 vs. 0.320–0.428).", False, False, None),
        ],
        [
            ("• De-Confounded Gate Verdict: ", True, False, NAVY),
            ("On Transformers, training-time +PhysAug boosts unseen OOF corruptions (+1.01 pp, ", False, False, None),
            *p_h,
            (" = 0.036; steam haze +2.88 pp, JPEG +2.03 pp), whereas 6-ch CLAHE gating significantly degrades stress (", False, False, None),
            *p_h,
            (" = 0.00083) and Ostrava (", False, False, None),
            *p_h,
            (" < 10⁻⁵) with 2–5× wider seed SD.", False, False, None),
        ],
        [
            ("• Architectural Sign-Flip: ", True, False, NAVY),
            ("Gate × PhysAug is modestly positive on local CNNs (+2.48 pp stress, ", False, False, None),
            *p_h,
            (" ≥ 0.096) yet still trails 3-ch SegFormer by 3.8–7.0 pp across every benchmark.", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=cx, top=res_y, width=cw, height=10.30, paragraphs=res_paras, font_pt=26.5, space_after_pt=9.0, line_spacing=1.08)

    # =========================================================================
    # COLUMN 3 (RIGHT): API 570 REPORT + CALIBRATION/FAILURES + CONCLUSIONS & REFS
    # =========================================================================
    rx, rw = 31.90, 15.20
    add_header(slide, left=rx, top=10.35, width=rw, text="API 570 / API 579-1 Field Report")
    h_fig8 = add_picture_native_width(slide, Path("outputs/figures/fig8_api570_inspection_sheet.png"), left=rx, top=11.20, width=rw)
    add_caption(
        slide,
        left=rx,
        top=11.20 + h_fig8 + 0.06,
        width=rw,
        text="Fig. 4. Automated 1-page IDMS screening sheet: magnetic 25 mm ArUco scaling (<0.01% synthetic error), ASME Sec. V checks, metallic ROI ASTM D610 grading, and merged API 579-1 LTA envelopes (795 pairs across 58/66 frames).",
        font_pt=19.5,
    )

    cal_top = 11.20 + h_fig8 + 1.25
    add_header(slide, left=rx, top=cal_top, width=rw, text="Calibration & Failure Audit")
    h_fig7 = add_picture_native_width(slide, Path("outputs/figures/fig7_uncertainty_and_risk_coverage.png"), left=rx, top=cal_top + 0.85, width=rw)
    add_caption(
        slide,
        left=rx,
        top=cal_top + 0.85 + h_fig7 + 0.06,
        width=rw,
        text="Fig. 5. Validation Temperature Scaling (T=1.533, −70.3% ECE on CorrFusion-Net TTA shown; −70.5% ECE on grouped SegFormer +PhysAug) and fail-safe Risk-Coverage lifting visual-triage safety to 98.31% at 10.6% deferral.",
        font_pt=19.5,
    )

    cal_body_y = cal_top + 0.85 + h_fig7 + 0.86
    cal_paras = [
        [
            ("• Honest Failure-Mode Audit: ", True, False, NAVY),
            ("Inspecting our 4 lowest-Dice VT and Ostrava frames confirms all worst errors are ", False, False, None),
            ("conservative over-calls", True, False, ACCENT_TEAL),
            (" (patina, rust-stained concrete, brown wood, stained paint)—never silent misses of severe active pits. In-domain boundary entropy correlates with error (", False, False, None),
            ("r = 0.613", True, False, NAVY),
            ("), flagging both the worst VT (P85) and Ostrava (P98) cases for manual review.", False, False, None),
        ],
        [
            ("• Construct Validity Note: ", True, False, NAVY),
            ("UT priority metrics reflect mask-derived visual-triage agreement (predicted vs. ground-truth masks); optical screening prioritizes follow-up UT grids and cannot replace physical wall-thickness UT or inspect CUI beneath intact jacketing.", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=rx, top=cal_body_y, width=rw, height=6.30, paragraphs=cal_paras, font_pt=26.5, space_after_pt=8.0, line_spacing=1.08)

    conc_top = 35.75
    add_header(slide, left=rx, top=conc_top, width=rw, text="Conclusions & Next Steps")
    conc_paras = [
        [
            ("1. Session-grouped splits are essential: ", True, False, NAVY),
            ("Image-level splits on public inspection datasets inflate mIoU by 1.0–2.3 pp.", False, False, None),
        ],
        [
            ("2. Simpler, faster Vision Transformers win: ", True, False, NAVY),
            ("3-ch SegFormer MiT-B1 + PhysAug outperforms heavy 24.4M CNNs and 6-ch gating across robustness, zero-shot industrial transfer, and 10.4 FPS CPU speed.", False, False, None),
        ],
        [
            ("3. Next Steps: ", True, False, NAVY),
            ("Validate physical caliper + printed 25 mm ArUco + LiDAR sizing on curved refinery pipe spools paired with API 570 UT thickness grids.", False, False, None),
        ],
    ]
    add_body_paragraphs(slide, left=rx, top=conc_top + 0.82, width=rw, height=5.40, paragraphs=conc_paras, font_pt=26.5, space_after_pt=7.0, line_spacing=1.07)

    # Bottom Right: References + Scannable GitHub QR Code
    ref_top = 42.00
    add_header(slide, left=rx, top=ref_top, width=rw, text="References & Open Code", font_pt=28.0)
    refs_paras = [
        [
            ("[1] API 570 (5th Ed., 2024); API RP 583 (2021).  [2] API 579-1 / ASME FFS-1 (2021).  [3] ASME BPVC Sec. V Art. 9 (2025).  [4] ASTM D610-08 / AMPP SSPC-VIS 2.  [5] Bianchi & Hebdon (2021), DOI:10.7294/16624663.  [6] Frič (2024), Ostrava Industrial Complexes, Zenodo 11235637.  [7] Xie et al., SegFormer, NeurIPS 2021.  [8] Guo et al., Calibration, ICML 2017.  [9] Garrido-Jurado et al., ArUco, PR 2014.", False, False, MUTED_TEXT),
        ],
    ]
    add_body_paragraphs(slide, left=rx, top=ref_top + 0.78, width=11.50, height=4.45, paragraphs=refs_paras, font_pt=19.5, align=PP_ALIGN.LEFT, space_after_pt=4.0, line_spacing=1.10)

    # GitHub QR code cleanly tucked at bottom-right corner
    qr_size = 3.25
    add_picture_native_width(slide, qr_path, left=rx + 11.85, top=ref_top + 0.78, width=qr_size)
    tb_qr = slide.shapes.add_textbox(Inches(rx + 11.65), Inches(ref_top + 0.78 + qr_size + 0.04), Inches(3.65), Inches(0.55))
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
    parser = argparse.ArgumentParser(description="Build the 48\" x 48\" 2027 IPEIA Student Poster PPTX.")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_SRC, help="Path to official IPEIA PPTX template")
    parser.add_argument("--out", type=Path, default=Path("poster/IPEIA_2027_STPT1076_Poster.pptx"), help="Output PPTX path")
    args = parser.parse_args()
    build_poster(template_src=args.template, out_pptx=args.out)
