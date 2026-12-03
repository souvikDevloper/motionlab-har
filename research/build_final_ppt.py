"""Build the 22-Slide Animated IIEST Shibpur Capstone Presentation:
  - c:/Users/SOUVIK/Downloads/motionlab-har/NeuroGait_Early_Warning_Final_Presentation.pptx
  - c:/Users/SOUVIK/Downloads/NeuroGait_Early_Warning_Final_Presentation.pptx

Design Highlights:
- Clean, human-crafted academic editorial light aesthetic (inspired by IIEST Shibpur + Apple Health / Nature Medicine)
- 22 detailed, judge-friendly slides organized into 5 clear presenter segments
- 6 embedded looping Animated GIF diagrams + 4 300-DPI benchmark charts + UI showcase + IIEST Shibpur crest
- Genuine OpenXML staggered element entrance animations (<p:timing>) + smooth slide transitions (<p:transition>)
- Built-in overflow estimator guaranteeing zero text-box collisions across all 22 slides
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from lxml import etree

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
V2 = REPO / "docs" / "ppt_v2"
IIEST_LOGO = Path(r"c:\Users\SOUVIK\Downloads\IIESTLogoTransparent.png")

# Clean Editorial Academic Palette (Zero dark-neon AI-slop!)
C_WHITE = RGBColor(255, 255, 255)
C_BG = RGBColor(250, 252, 254)        # Crisp Alabaster White
C_CARD = RGBColor(243, 246, 250)      # Soft Architectural Slate (#F3F6FA)
C_TINT_TEAL = RGBColor(240, 253, 250) # #F0FDFA
C_TINT_BLUE = RGBColor(239, 246, 255) # #EFF6FF
C_TINT_VIOL = RGBColor(245, 243, 255) # #F5F3FF
C_TINT_AMB = RGBColor(255, 251, 235)  # #FFFBEB
C_TINT_RED = RGBColor(254, 242, 242)  # #FEF2F2

C_LINE = RGBColor(208, 218, 230)      # Crisp Hairline Border (#D0DAE6)
C_INK = RGBColor(18, 30, 49)          # Deep Charcoal Navy (#121E31)
C_NAVY = RGBColor(31, 56, 100)        # IIEST Oxford Navy (#1F3864)
C_MUTED = RGBColor(78, 93, 115)       # Slate Gray (#4E5D73)

C_TEAL = RGBColor(13, 148, 136)       # Medical Emerald (#0D9488)
C_BLUE = RGBColor(37, 99, 235)        # Royal Cobalt (#2563EB)
C_VIOLET = RGBColor(109, 40, 217)     # Cortical Violet (#6D28D9)
C_AMBER = RGBColor(217, 119, 6)       # Clinical Amber (#D97706)
C_RED = RGBColor(220, 38, 38)         # Triage Crimson (#DC2626)

FONT = "Segoe UI"
TOTAL_SLIDES = 22

TEAM_MEMBERS = [
    "Souvik Ghosh",
    "Soumen Maity",
    "Saurav Singh",
    "Rudra Narayan Chaudhuary",
    "Ashish Kora",
]
MENTOR = "Prof. Soumen Mallik"
DEPT = "Department of Computer Science and Technology"
INST = "Indian Institute of Engineering Science and Technology, Shibpur"


def init_slide(prs, kind="fade"):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_BG
    bg.line.fill.background()

    # Top crisp dual-tone academic bar
    b1 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(8.8), Inches(0.06))
    b1.fill.solid(); b1.fill.fore_color.rgb = C_NAVY; b1.line.fill.background()
    b2 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.8), Inches(0), Inches(4.533), Inches(0.06))
    b2.fill.solid(); b2.fill.fore_color.rgb = C_TEAL; b2.line.fill.background()

    s._anim_targets = []
    add_transition(s, kind)
    return s


def add_transition(slide, kind="fade"):
    sld = slide._element
    ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    old = sld.find(f"{{{ns}}}transition")
    if old is not None:
        sld.remove(old)
    tr = etree.Element(f"{{{ns}}}transition", spd="med", advClick="1")
    if kind == "push":
        etree.SubElement(tr, f"{{{ns}}}push", dir="l")
    elif kind == "wipe":
        etree.SubElement(tr, f"{{{ns}}}wipe", dir="l")
    else:
        etree.SubElement(tr, f"{{{ns}}}fade", thruBlk="0")
    sld.append(tr)


def apply_entrance_animations(slide):
    """Add smooth staggered auto-entrance Fade animations (<p:timing>) to registered shapes.

    Shapes animate in smoothly one after another (160ms stagger) right as the slide appears,
    giving rich dynamic motion in Slide Show (F5) without forcing manual clicks per bullet!
    """
    shape_ids = getattr(slide, "_anim_targets", [])
    if not shape_ids:
        return
    ns_p = "http://schemas.openxmlformats.org/presentationml/2006/main"
    sld = slide._element
    old = sld.find(f"{{{ns_p}}}timing")
    if old is not None:
        sld.remove(old)

    timing = etree.Element(f"{{{ns_p}}}timing")
    tn_lst = etree.SubElement(timing, f"{{{ns_p}}}tnLst")
    par_root = etree.SubElement(tn_lst, f"{{{ns_p}}}par")
    ctn_root = etree.SubElement(par_root, f"{{{ns_p}}}cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    child_root = etree.SubElement(ctn_root, f"{{{ns_p}}}childTnLst")

    seq = etree.SubElement(child_root, f"{{{ns_p}}}seq", concurrent="1", nextAc="seek")
    ctn_seq = etree.SubElement(seq, f"{{{ns_p}}}cTn", id="2", dur="indefinite", nodeType="mainSeq")
    child_seq = etree.SubElement(ctn_seq, f"{{{ns_p}}}childTnLst")

    # Single click/auto group triggered immediately on slide entry (delay=0 withPrev)
    par_grp = etree.SubElement(child_seq, f"{{{ns_p}}}par")
    ctn_grp = etree.SubElement(par_grp, f"{{{ns_p}}}cTn", id="3", fill="hold")
    st_grp = etree.SubElement(ctn_grp, f"{{{ns_p}}}stCondLst")
    etree.SubElement(st_grp, f"{{{ns_p}}}cond", delay="0")
    child_grp = etree.SubElement(ctn_grp, f"{{{ns_p}}}childTnLst")

    next_id = 4
    for idx, sp_id in enumerate(shape_ids):
        delay_ms = str(120 + idx * 150)
        par_item = etree.SubElement(child_grp, f"{{{ns_p}}}par")
        ctn_item = etree.SubElement(
            par_item, f"{{{ns_p}}}cTn",
            id=str(next_id), presetID="10", presetClass="entr", presetSubtype="0",
            fill="hold", nodeType="withEffect" if idx == 0 else "afterEffect"
        )
        next_id += 1
        st_i = etree.SubElement(ctn_item, f"{{{ns_p}}}stCondLst")
        etree.SubElement(st_i, f"{{{ns_p}}}cond", delay=delay_ms)
        ch_i = etree.SubElement(ctn_item, f"{{{ns_p}}}childTnLst")

        # Visibility set -> visible
        set_el = etree.SubElement(ch_i, f"{{{ns_p}}}set")
        cbh_s = etree.SubElement(set_el, f"{{{ns_p}}}cBhvr")
        ctn_s = etree.SubElement(cbh_s, f"{{{ns_p}}}cTn", id=str(next_id), dur="1", fill="hold")
        next_id += 1
        st_s = etree.SubElement(ctn_s, f"{{{ns_p}}}stCondLst")
        etree.SubElement(st_s, f"{{{ns_p}}}cond", delay="0")
        tgt_s = etree.SubElement(cbh_s, f"{{{ns_p}}}tgtEl")
        etree.SubElement(tgt_s, f"{{{ns_p}}}spTgt", spid=str(sp_id))
        attr_s = etree.SubElement(cbh_s, f"{{{ns_p}}}attrNameLst")
        etree.SubElement(attr_s, f"{{{ns_p}}}attrName").text = "style.visibility"
        to_s = etree.SubElement(set_el, f"{{{ns_p}}}to")
        etree.SubElement(to_s, f"{{{ns_p}}}strVal", val="visible")

        # Smooth 380ms Fade filter
        anim_eff = etree.SubElement(ch_i, f"{{{ns_p}}}animEffect", transition="in", filter="fade")
        cbh_e = etree.SubElement(anim_eff, f"{{{ns_p}}}cBhvr")
        etree.SubElement(cbh_e, f"{{{ns_p}}}cTn", id=str(next_id), dur="380")
        next_id += 1
        tgt_e = etree.SubElement(cbh_e, f"{{{ns_p}}}tgtEl")
        etree.SubElement(tgt_e, f"{{{ns_p}}}spTgt", spid=str(sp_id))

    prev_lst = etree.SubElement(seq, f"{{{ns_p}}}prevCondLst")
    c_p = etree.SubElement(prev_lst, f"{{{ns_p}}}cond", evt="onPrev", delay="0")
    etree.SubElement(c_p, f"{{{ns_p}}}tgtEl").append(etree.Element(f"{{{ns_p}}}sldTgt"))
    next_lst = etree.SubElement(seq, f"{{{ns_p}}}nextCondLst")
    c_n = etree.SubElement(next_lst, f"{{{ns_p}}}cond", evt="onNext", delay="0")
    etree.SubElement(c_n, f"{{{ns_p}}}tgtEl").append(etree.Element(f"{{{ns_p}}}sldTgt"))

    # Initial build list (hides animated shapes prior to fade-in)
    bld_lst = etree.SubElement(timing, f"{{{ns_p}}}bldLst")
    for sp_id in shape_ids:
        etree.SubElement(bld_lst, f"{{{ns_p}}}bldP", spid=str(sp_id), grpId="0", animBg="1")

    sld.append(timing)


def register_anim(slide, shape):
    slide._anim_targets.append(shape.shape_id)
    return shape


def add_centered_chart(slide, img_path: Path, top: float = 1.42, height: float = 3.74):
    from PIL import Image as PILImage
    with PILImage.open(img_path) as im:
        aspect = im.width / im.height
    width = height * aspect
    left = (13.333 - width) / 2.0
    pic = slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), height=Inches(height))
    register_anim(slide, pic)
    return pic


def add_line(slide, x, y, w, h=0.012, col=C_LINE):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    return sh


def add_txt(slide, x, y, w, h, text, size=14, color=C_INK, bold=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_header(slide, eyebrow: str, title: str, subtitle: str, num: int, presenter: str = ""):
    assert len(title) <= 68, f"Slide {num} title too long ({len(title)} chars): {title}"
    assert len(subtitle) <= 118, f"Slide {num} subtitle too long ({len(subtitle)} chars): {subtitle}"

    tag = f"{eyebrow.upper()}   ·   PRESENTER: {presenter.upper()}" if presenter else eyebrow.upper()
    add_txt(slide, 0.62, 0.20, 10.5, 0.25, tag, size=9.8, color=C_TEAL, bold=True)
    if IIEST_LOGO.exists():
        slide.shapes.add_picture(str(IIEST_LOGO), Inches(12.18), Inches(0.18), height=Inches(0.56))

    add_txt(slide, 0.62, 0.45, 11.4, 0.46, title, size=23, color=C_NAVY, bold=True)
    add_txt(slide, 0.62, 0.92, 11.9, 0.34, subtitle, size=12.2, color=C_MUTED)
    add_line(slide, 0.62, 1.32, 12.10, 0.012, C_LINE)

    # Footer
    add_line(slide, 0.62, 7.00, 12.10, 0.010, C_LINE)
    add_txt(slide, 0.62, 7.06, 10.2, 0.28,
            f"NeuroGait · CST, IIEST Shibpur  |  Team: S. Ghosh, S. Maity, S. Singh, R. N. Chaudhuary, A. Kora  |  Mentor: {MENTOR}",
            size=8.8, color=C_MUTED)
    add_txt(slide, 11.42, 7.05, 1.30, 0.28, f"{num:02d} / {TOTAL_SLIDES}", size=9.8, color=C_NAVY, bold=True, align=PP_ALIGN.RIGHT)


def add_takeaway(slide, text: str, accent=C_TEAL, fill=C_TINT_TEAL):
    assert len(text) <= 138, f"Takeaway too long ({len(text)}): {text}"
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.62), Inches(6.38), Inches(12.10), Inches(0.48))
    sh.adjustments[0] = 0.18
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = accent; sh.line.width = Pt(1.2)
    tf = sh.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18); tf.margin_right = Inches(0.16)
    p = tf.paragraphs[0]
    r1 = p.add_run(); r1.text = "JUDGE TAKEAWAY:  "; r1.font.name = FONT; r1.font.size = Pt(10.5); r1.font.bold = True; r1.font.color.rgb = accent
    r2 = p.add_run(); r2.text = text; r2.font.name = FONT; r2.font.size = Pt(10.8); r2.font.bold = True; r2.font.color.rgb = C_INK
    register_anim(slide, sh)


def add_card(slide, x, y, w, h, title: str, bullets: list[str], accent=C_NAVY, fill=C_CARD, title_sz=13.5, body_sz=11.2, animate=True):
    """Single-TextFrame Card with compile-time overflow protection so text NEVER touches borders."""
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.05
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = C_LINE; sh.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.12), Inches(0.06), Inches(max(0.20, h - 0.24)))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.11), Inches(w - 0.30), Inches(h - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)

    # Title paragraph inside SAME text frame -> impossible to collide with bullets!
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    rt = p0.add_run()
    rt.text = title
    rt.font.name = FONT; rt.font.size = Pt(title_sz); rt.font.bold = True; rt.font.color.rgb = accent

    # Estimate vertical height in inches to catch any potential overflow at build time!
    usable_w_in = w - 0.34
    chars_per_line = max(18, int(usable_w_in * 72.0 / (body_sz * 0.54)))
    title_chars_line = max(14, int(usable_w_in * 72.0 / (title_sz * 0.58)))
    used_pt = math.ceil(len(title) / title_chars_line) * (title_sz * 1.32) + 5

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        rb = p.add_run()
        rb.text = "•  " + b
        rb.font.name = FONT; rb.font.size = Pt(body_sz); rb.font.color.rgb = C_INK
        lines = math.ceil((len(b) + 3) / chars_per_line)
        used_pt += lines * (body_sz * 1.32) + 4

    avail_pt = (h - 0.22) * 72.0
    if used_pt > avail_pt:
        raise ValueError(f"TEXT OVERFLOW PREVENTED in card '{title}': needs {used_pt:.0f}pt > {avail_pt:.0f}pt (h={h}\", w={w}\")")

    if animate:
        register_anim(slide, sh)
        register_anim(slide, tb)
    return sh


def add_stat(slide, x, y, w, h, big: str, label: str, sub: str = "", accent=C_TEAL, fill=C_WHITE):
    """Spacious KPI Stat Box — single text_frame so number, label & caption never overlap."""
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = accent; sh.line.width = Pt(1.5)

    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14); tf.margin_right = Inches(0.14)
    tf.margin_top = Pt(4); tf.margin_bottom = Pt(4)

    p1 = tf.paragraphs[0]; p1.space_after = Pt(2)
    r1 = p1.add_run(); r1.text = big; r1.font.name = FONT; r1.font.size = Pt(23); r1.font.bold = True; r1.font.color.rgb = accent

    p2 = tf.add_paragraph(); p2.space_after = Pt(1)
    r2 = p2.add_run(); r2.text = label; r2.font.name = FONT; r2.font.size = Pt(10.8); r2.font.bold = True; r2.font.color.rgb = C_INK

    if sub:
        p3 = tf.add_paragraph()
        r3 = p3.add_run(); r3.text = sub; r3.font.name = FONT; r3.font.size = Pt(9.5); r3.font.color.rgb = C_MUTED

    register_anim(slide, sh)
    return sh


def add_table_box(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float], highlight_rows=()):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, hd in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = hd; r.font.name = FONT; r.font.size = Pt(10.2); r.font.bold = True; r.font.color.rgb = C_WHITE

    for ri, row in enumerate(rows, 1):
        is_hi = (ri - 1) in highlight_rows
        bg_c = C_TINT_TEAL if is_hi else (C_WHITE if ri % 2 == 1 else C_CARD)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            r.font.name = FONT; r.font.size = Pt(10.0)
            r.font.bold = is_hi or (ci == 0)
            r.font.color.rgb = C_TEAL if (is_hi and ci > 0) else C_INK

    register_anim(slide, tbl_shape)
    return tbl_shape


def notes(slide, txt: str):
    slide.notes_slide.notes_text_frame.text = txt


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ==================== SLIDE 01: TITLE & FULL TEAM CREDITS ====================
    s = init_slide(prs, "fade")
    if IIEST_LOGO.exists():
        s.shapes.add_picture(str(IIEST_LOGO), Inches(0.65), Inches(0.35), height=Inches(1.12))
    add_txt(s, 1.95, 0.45, 8.8, 0.34, "FINAL YEAR CAPSTONE PROJECT  ·  WEARABLE EDGE AI & DIGITAL MEDICINE", size=11.5, color=C_TEAL, bold=True)
    add_txt(s, 1.95, 0.80, 8.8, 0.55, f"{DEPT}\n{INST}", size=12.5, color=C_MUTED, bold=True)
    add_line(s, 0.65, 1.62, 12.03, 0.015, C_LINE)

    add_txt(s, 0.65, 1.82, 7.15, 1.45,
            "NeuroGait: Wearable Early-Warning\nSystem for Parkinson's & Alzheimer's\nCognitive-Motor Decline",
            size=29, color=C_NAVY, bold=True)
    add_txt(s, 0.65, 3.45, 7.05, 0.80,
            "Continuous smartphone & smartwatch movement tracking that learns a personal walking baseline, detects mild stage-by-stage symptom drift, and triggers timely doctor check-ups.",
            size=12.8, color=C_MUTED)

    # Team & Mentor Card Box on Bottom Left
    add_card(s, 0.65, 4.40, 4.45, 2.55, "Presented By (Project Team)", [
        "Souvik Ghosh",
        "Soumen Maity",
        "Saurav Singh",
        "Rudra Narayan Chaudhuary",
        "Ashish Kora",
    ], accent=C_NAVY, fill=C_CARD, title_sz=13, body_sz=11.5)

    add_card(s, 5.28, 4.40, 2.52, 2.55, "Under Mentorship Of", [
        "Prof. Soumen Mallik",
        "Dept. of Computer Science & Technology, IIEST Shibpur",
    ], accent=C_TEAL, fill=C_TINT_TEAL, title_sz=13, body_sz=11.2)

    pic1 = s.shapes.add_picture(str(V2 / "anim_light_wearables.gif"), Inches(8.02), Inches(1.82), width=Inches(4.68))
    register_anim(s, pic1)
    add_stat(s, 8.02, 5.42, 2.26, 1.53, "4 Cohorts", "SHA-256 Verified", "UCI & PhysioNet Data", C_NAVY, C_WHITE)
    add_stat(s, 10.44, 5.42, 2.26, 1.53, "100% Local", "ONNX WebAssembly", "Phone & Watch PWA", C_TEAL, C_WHITE)
    notes(s, "Slide 1 (Souvik Ghosh): Greet the judges and Prof. Soumen Mallik. Introduce our team (Souvik, Soumen, Saurav, Rudra Narayan, Ashish) and our project NeuroGait — a health-tracker style early-warning app for Parkinson's and cognitive-motor decline.")

    # ==================== SLIDE 02: EXECUTIVE SUMMARY & TEAM ROADMAP ====================
    s = init_slide(prs, "push")
    add_header(s, "01 · Executive Overview", "Project At-a-Glance & 5-Speaker Presentation Flow",
               "How everyday wearable sensors catch mild neurological movement shifts early enough for clinical intervention.", 2, "Souvik Ghosh")
    add_stat(s, 0.62, 1.50, 2.86, 1.32, "95.55%", "Activity Gatekeeper Acc.", "UCI HAR · 30 Subjects", C_TEAL)
    add_stat(s, 3.70, 1.50, 2.86, 1.32, "52 / 211", "Pre-Freeze Events Warned", "1.12s Lead · 3.7x Logistic", C_BLUE)
    add_stat(s, 6.78, 1.50, 2.86, 1.32, "0.890", "Parkinson's Screening AUROC", "+11.7 pp Hospital Holdout", C_AMBER)
    add_stat(s, 9.86, 1.50, 2.86, 1.32, "95.61%", "Multi-Disease NDD AUROC", "PD · Huntington's · ALS", C_VIOLET)

    add_card(s, 0.62, 3.04, 5.90, 3.12, "What Was Broken vs. What We Built", [
        "Fixed Python 3.10 crashes and weak 16-feature baselines (0.745 AUROC) in the starter prototype.",
        "Trained 4 new SOTA pipelines: SE-ResBiGRU-Attn ONNX, 95-feature NeuroFoG Ensemble, 68-feature Plantar PD Staging, and Dual-Task Cognitive Screening.",
        "Built an installable Mobile PWA + Smartwatch UI with live 30s phone IMU capture & 16-week personal drift alerts.",
    ], C_NAVY, C_CARD, body_sz=11.0)

    add_card(s, 6.82, 3.04, 5.90, 3.12, "5-Member Presentation Structure", [
        "1 · Souvik Ghosh (Slides 1–4): Clinical Crisis & Dual Brain-Gait Pathways.",
        "2 · Soumen Maity (Slides 5–9): Literature Gap, Edge Architecture & Biomarkers.",
        "3 · Saurav Singh (Slides 10–13): Stage 0 HAR Gatekeeper & Stage 1 Freeze Warning.",
        "4 · Rudra Narayan Chaudhuary (Slides 14–17): Stage 2 PD Staging & Stage 3 Dual-Task.",
        "5 · Ashish Kora (Slides 18–22): Personal Baseline Alert, Live App Demo & Roadmap.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.8)
    add_takeaway(s, "NeuroGait unifies activity gating, multi-stage motor & cognitive-gait biomarkers, and personal baseline tracking in one offline-ready app.")
    notes(s, "Slide 2 (Souvik Ghosh): Give the panel the 4 headline benchmark numbers and introduce how our 5 teammates will walk through the clinical motivation, ML engineering, benchmarks, and live demo.")

    # ==================== SLIDE 03: THE CLINICAL CRISIS ====================
    s = init_slide(prs, "fade")
    add_header(s, "02 · Clinical Problem Statement", "Why Neurodegenerative Diseases Are Caught Too Late",
               "Both Parkinson's and Alzheimer's progress across silent prodromal stages years before a patient visits a neurologist.", 3, "Souvik Ghosh")
    add_stat(s, 0.62, 1.52, 3.85, 1.42, "60% – 70%", "Dopamine Neurons Already Lost", "By the time clinical PD tremor/rigidity is diagnosed", C_RED, C_TINT_RED)
    add_stat(s, 4.74, 1.52, 3.85, 1.42, "5 – 7 Years", "Early Gait Drift Window", "Dual-task gait variability precedes dementia onset", C_AMBER, C_TINT_AMB)
    add_stat(s, 8.87, 1.52, 3.85, 1.42, "< 15 Mins", "Once-a-Year Clinic Snapshot", "Misses day-to-day home fatigue & subtle progression", C_BLUE, C_TINT_BLUE)

    add_card(s, 0.62, 3.16, 5.90, 3.00, "Why Episodic Hospital Check-ups Miss Early Stages", [
        "Patients compensate consciously ('white-coat performance') during brief 10-meter hospital hallway walks.",
        "Mild Stage-1 unilateral asymmetry or cognitive hesitation appears intermittently during natural daily walking.",
        "Without objective longitudinal records, families mistake early bradykinesia or MCI gait slowing for 'normal aging'.",
    ], C_NAVY, C_CARD)

    add_card(s, 6.82, 3.16, 5.90, 3.00, "Our Solution: Passive Health-Tracker Style Screening", [
        "Works just like smartwatch atrial-fibrillation alerts: collect short routine walks on devices people already carry.",
        "Flag persistent stage shifts relative to the user's OWN baseline — never panic-alerting on one tired day.",
        "Prompt an early GP / Neurologist check-up while neuroprotective therapy and fall prevention help most.",
    ], C_TEAL, C_TINT_TEAL)
    add_takeaway(s, "NeuroGait does NOT replace doctors — it closes the 5–7 year gap that brings at-risk individuals into a doctor's clinic early.")
    notes(s, "Slide 3 (Souvik Ghosh): Emphasize that 60-70% of substantia nigra neurons are gone before standard diagnosis. Our goal is early check-up triage, just like an Apple Watch heart notification.")

    # ==================== SLIDE 04: ANIMATED BRAIN-TO-GAIT DUAL PATHWAYS ====================
    s = init_slide(prs, "push")
    add_header(s, "03 · Neurological Foundation (Animated)", "Walking as the 'Sixth Vital Sign': Two Brain-to-Gait Circuits",
               "Why movement kinematics capture both subcortical Parkinsonian motor loss and cortical cognitive-motor decline.", 4, "Souvik Ghosh")
    p4 = s.shapes.add_picture(str(V2 / "anim_light_brain_gait.gif"), Inches(0.62), Inches(1.50), width=Inches(6.05))
    register_anim(s, p4)
    add_card(s, 6.92, 1.50, 5.80, 2.22, "Pathway 1 · Parkinson's Motor Circuit (Basal Ganglia)", [
        "Dopamine depletion in the substantia nigra impairs automatic stride rhythm generation and postural scaling.",
        "Measurable gait signs: shortened Center-of-Pressure excursion, left/right swing asymmetry, blunted toe push-off, and 3–8 Hz pre-freeze oscillations.",
    ], C_TEAL, C_TINT_TEAL, body_sz=11.0)
    add_card(s, 6.92, 3.92, 5.80, 2.24, "Pathway 2 · Cognitive-Motor Circuit (MCI / Alzheimer's Proxy)", [
        "Walking while thinking ('Serial-7 dual-tasking') shares prefrontal-hippocampal executive attention networks.",
        "When cognitive reserve declines, mental load starves gait control — causing a sharp surge in stride-to-stride variability (Montero-Odasso et al., JAMA Neurology 2017).",
    ], C_VIOLET, C_TINT_VIOL, body_sz=10.8)
    add_takeaway(s, "One wearable IMU sensor captures both motor automaticity (Parkinson's) and dual-task executive control (MCI/Alzheimer's proxy).", C_VIOLET, C_TINT_VIOL)
    notes(s, "Slide 4 (Souvik Ghosh): Point to the animated schematic on the left showing neural impulses descending from the Basal Ganglia loop vs the Cortical-Hippocampal loop into distinct waveform signatures.")

    # ==================== SLIDE 05: LITERATURE GAP & COMPARISON ====================
    s = init_slide(prs, "fade")
    add_header(s, "04 · Related Work & Gap Analysis", "How NeuroGait Advances Beyond Existing Gait Tools",
               "Bridging clinical biomechanics laboratories and privacy-preserving consumer smartphones/smartwatches.", 5, "Soumen Maity")
    add_table_box(
        s, 0.62, 1.54, 12.10, 4.62,
        ["System / Approach", "Sensor Hardware", "Disease Scope", "Baseline Method", "Privacy & Deployment", "Key Limitation"],
        [
            ["Hospital Gait Mats (GAITRite)", "$25,000 Clinic Mat", "PD Motor Only", "Population Cutoff", "In-Clinic Only", "Cannot track daily home progression"],
            ["Cloud Fitness Trackers", "Phone / Watch", "Step Counts Only", "Daily Step Goal", "Cloud Server Upload", "No neurological rhythm/PCI biomarkers"],
            ["Lab FoG Wearables", "3 Strapped IMUs", "Freeze Event Only", "Fixed Global Threshold", "Offline MATLAB", "High false alarms across unseen people"],
            ["Original Starter Repo", "CSV Replay Only", "Weak Baseline (0.745)", "None (Static Tables)", "Broken on Py 3.10", "No live IMU, no dual-task, no PWA"],
            ["NeuroGait (Ours)", "Phone + Watch + Insole", "PD Stages + FoG + Dual-Task", "5-Walk Personal MAD", "100% On-Device ONNX PWA", "Prospective pre-diagnosis trial next"],
        ],
        [2.25, 1.75, 2.05, 1.85, 2.05, 2.15],
        highlight_rows=(4,)
    )
    add_takeaway(s, "NeuroGait is the only zero-cloud WebAssembly PWA uniting walk gating, PD staging, FoG warning, and dual-tasking.")
    notes(s, "Slide 5 (Soumen Maity): Contrast expensive $25k clinic mats and step-count apps with NeuroGait's on-device ONNX WebAssembly approach and self-referenced personal baseline.")

    # ==================== SLIDE 06: PRODUCT ECOSYSTEM (ANIMATED WEARABLES) ====================
    s = init_slide(prs, "push")
    add_header(s, "05 · Multi-Device Ecosystem (Animated)", "Installable Across Play Store (TWA), iOS & Smartwatches",
               "Designed so anyone can run a 30-second gait check with a pocket phone today, or pair wrist/insole sensors.", 6, "Soumen Maity")
    p6 = s.shapes.add_picture(str(V2 / "anim_light_wearables.gif"), Inches(0.62), Inches(1.52), width=Inches(6.00))
    register_anim(s, p6)
    add_card(s, 6.86, 1.52, 5.86, 1.44, "1 · Consumer Smartphone (Android Play Store TWA / iOS PWA)", [
        "Uses standard HTML5 DeviceMotion API at 50 Hz in front pocket or waist; installs offline via Service Worker.",
    ], C_BLUE, C_TINT_BLUE)
    add_card(s, 6.86, 3.10, 5.86, 1.44, "2 · Smartwatch Companion UI (Apple Watch / WearOS Concept)", [
        "Displays at-a-glance Stage Ring (Stage 0 Green / Mild Watch Amber / Stage 2 Check-up Red), cadence & CV%.",
    ], C_TEAL, C_TINT_TEAL)
    add_card(s, 6.86, 4.68, 5.86, 1.48, "3 · Clinical Export for Neurologists & GPs", [
        "One-click CSV export of 16-week longitudinal stride variability, asymmetry, and dual-task cost for doctor review.",
    ], C_AMBER, C_TINT_AMB)
    add_takeaway(s, "Zero custom hardware required to start — works immediately on standard smartphones over HTTPS while supporting clinical insoles.")
    notes(s, "Slide 6 (Soumen Maity): Walk judges through the three form factors shown in the animated diagram and how Web App Manifest + TWA makes it Play Store and iOS ready.")

    # ==================== SLIDE 07: END-TO-END EDGE AI PIPELINE (ANIMATED) ====================
    s = init_slide(prs, "fade")
    add_header(s, "06 · System Architecture (Animated)", "5-Stage Private On-Device Edge-AI Inference Pipeline",
               "Raw sensor streams stay 100% inside the user's browser — ONNX Runtime Web executes inside a dedicated Web Worker.", 7, "Soumen Maity")
    p7 = s.shapes.add_picture(str(V2 / "anim_light_pipeline.gif"), Inches(0.62), Inches(1.48), width=Inches(12.10))
    register_anim(s, p7)
    add_card(s, 0.62, 4.38, 3.88, 1.82, "Signal Conditioning", [
        "Linear timestamp resampling to uniform 50 Hz; automatic m/s² to g unit conversion & gravity detrending.",
    ], C_TEAL, C_CARD, body_sz=10.8)
    add_card(s, 4.73, 4.38, 3.88, 1.82, "Dual ONNX WebAssembly Worker", [
        "Non-blocking predict-worker.js runs SE-ResBiGRU-Attn (863 KiB) + NeuroGait Engine (15.6 KiB) in < 2 ms.",
    ], C_BLUE, C_CARD, body_sz=10.8)
    add_card(s, 8.84, 4.38, 3.88, 1.82, "Persistence-Gated Alerting", [
        "Local browser storage tracks weekly sessions, firing check-up alerts only on sustained multi-week drift.",
    ], C_VIOLET, C_CARD, body_sz=10.8)
    add_takeaway(s, "Running inference in WebAssembly guarantees medical privacy, zero server cost, and instant offline operation.")
    notes(s, "Slide 7 (Soumen Maity): Trace the animated green bar across all 5 stages from 50 Hz IMU capture to persistence-gated doctor triage.")

    # ==================== SLIDE 08: FOUR PUBLIC DATASETS & ZERO LEAKAGE ====================
    s = init_slide(prs, "push")
    add_header(s, "07 · Datasets & Validation Rigor", "Four SHA-256 Verified Clinical Cohorts · Zero Subject Leakage",
               "Every model is evaluated on unseen participants or unseen hospital protocols — never mixing windows from one person.", 8, "Soumen Maity")
    add_table_box(
        s, 0.62, 1.52, 12.10, 3.25,
        ["Dataset (Source)", "Cohort Size", "Sensors & Rate", "Clinical / Activity Task", "Strict Holdout Split"],
        [
            ["UCI HAR (Smartphone)", "30 subjects · 10,299 win", "Phone Accel+Gyro · 50 Hz", "6-Class Activity & Walk Gatekeeper", "16 Fit / 5 Val / 9 Official Test Subj"],
            ["UCI Daphnet FoG", "10 PD patients · 61,980 win", "Ankle/Thigh/Trunk · 64 Hz", "0.5–2.0s Pre-Freeze Early Warning", "Nested Leave-One-Patient-Out (10-Fold)"],
            ["PhysioNet GaitPDB v1.0", "165 subj (93 PD, 72 Ctrl)", "16 Plantar Sensors · 100 Hz", "PD Detection, H&Y Stages & Dual-Task", "Leave-One-Hospital-Out (Ga / Ju / Si) + CV5"],
            ["PhysioNet GaitNDD v1.0", "63 subj (PD, HD, ALS, Ctrl)", "Bilateral Stride Intervals", "Multi-Disease Neurodegenerative Screen", "5-Fold Subject-Independent Stratified CV"],
        ],
        [2.35, 2.15, 2.20, 2.70, 2.70],
        highlight_rows=(1, 2, 3)
    )
    add_card(s, 0.62, 4.94, 5.90, 1.28, "Leak-Proof Preprocessing Guarantee", [
        "All scalers (Standard/Robust) and inner alert thresholds are fitted strictly inside training folds before scoring held-out people.",
    ], C_NAVY, C_TINT_BLUE, body_sz=10.8)
    add_card(s, 6.82, 4.94, 5.90, 1.28, "Cryptographic Reproducibility", [
        "Automated fetch_data.py verifies publisher SHA-256 manifests for all 192 GaitPDB, 65 GaitNDD, 17 Daphnet & UCI archives.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.8)
    add_takeaway(s, "Zero person-overlap across train/val/test ensures our accuracy & AUROC numbers reflect genuine generalization to new patients.")
    notes(s, "Slide 8 (Soumen Maity): Judges often ask 'did windows from the same person leak into train and test?' — emphasize our strict participant and hospital holdouts.")

    # ==================== SLIDE 09: DIGITAL BIOMARKER MATH & ANIMATED WAVEFORMS ====================
    s = init_slide(prs, "fade")
    add_header(s, "08 · Feature Engineering (Animated)", "Interpretable Biomechanical & Spectral Gait Biomarkers",
               "Translating raw acceleration and foot-force waveforms into clinically meaningful movement signatures.", 9, "Soumen Maity")
    p9 = s.shapes.add_picture(str(V2 / "anim_light_waveforms.gif"), Inches(0.62), Inches(1.50), width=Inches(6.15))
    register_anim(s, p9)
    add_card(s, 7.00, 1.50, 5.72, 1.48, "1 · Moore's Freeze Index (3–8 Hz / 0.5–3 Hz)", [
        "Log-ratio of high-frequency trembling/festination power (3–8 Hz) to normal stepping power (0.5–3 Hz) on Hann-windowed FFT.",
    ], C_AMBER, C_TINT_AMB, body_sz=10.6)
    add_card(s, 7.00, 3.10, 5.72, 1.48, "2 · Phase Coordination Index (PCI · Plotnik & Hausdorff)", [
        "Combines bilateral anti-phase error |φ − 180°|/180° + phase CV% to quantify left–right stepping dyscoordination.",
    ], C_BLUE, C_TINT_BLUE, body_sz=10.6)
    add_card(s, 7.00, 4.70, 5.72, 1.50, "3 · Stride Variability (CV%) & Center-of-Pressure (CoP)", [
        "Stride-time CV = σ/μ, IQR/median spread, heel-to-forefoot impulse ratio, and AP/ML Center-of-Pressure velocity.",
    ], C_VIOLET, C_TINT_VIOL, body_sz=10.6)
    add_takeaway(s, "Every feature maps directly to a clinical sign neurologists examine: rhythm, symmetry, push-off force, and freeze tremor.")
    notes(s, "Slide 9 (Soumen Maity): Hand off after explaining the 3 core mathematical biomarker families illustrated by the scrolling waveforms.")

    # ==================== SLIDE 10: STAGE 0 DEEP MODEL ARCHITECTURE ====================
    s = init_slide(prs, "push")
    add_header(s, "09 · Stage 0 Deep Learning Architecture", "Physics-Informed SE-ResBiGRU-Attn Network (ONNX)",
               "Why standard CNN-LSTMs fail when a phone rotates in a pocket — and how our in-graph physics layer solves it.", 10, "Saurav Singh")
    add_card(s, 0.62, 1.54, 3.85, 2.25, "Block 1 · In-Graph Physics Stem (17 Ch)", [
        "Accepts raw [Batch, 128, 6] IMU tensor.",
        "Computes 3D Euclidean magnitudes ||a||, ||ω|| (100% invariant to 3D rotation!).",
        "Adds 3D temporal jerk Δa, Δω + static posture gravity vector.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.6)
    add_card(s, 4.74, 1.54, 3.85, 2.25, "Block 2 · Multi-Scale SE-ResNet", [
        "Parallel 3×1 (fine heel-strike transient) and 7×1 (stride-level) 1D convolutions.",
        "Squeeze-and-Excitation (SE) channel gating dynamically down-weights noisy axes.",
    ], C_BLUE, C_TINT_BLUE, body_sz=10.6)
    add_card(s, 8.87, 1.54, 3.85, 2.25, "Block 3 · BiGRU + Self-Attention", [
        "Bidirectional GRU (128 hidden) models temporal gait cycle transitions.",
        "Learned Softmax Temporal Attention pools the cleanest steps → 6 activity probs.",
    ], C_VIOLET, C_TINT_VIOL, body_sz=10.6)

    add_card(s, 0.62, 4.00, 12.10, 2.18, "Robustness Training Regimen & Complementary 561-Feature Stacked Ensemble", [
        "Trained for 36 epochs with AdamW + Cosine Annealing + Label Smoothing (0.04) + 65% on-the-fly 3D random rotations (±28°), Gaussian noise (0.02–0.35σ), scale jitter, and 10% sensor block dropout.",
        "Exported to self-contained ONNX Opset 17 (862.7 KiB, max numerical discrepancy vs. PyTorch = 3.58 × 10⁻⁷).",
        "Also trained a Stacked LightGBM + RBF-SVM + Logistic Ensemble on the 561 engineered smartphone features (95.55% clean accuracy).",
    ], C_NAVY, C_CARD, body_sz=10.8)
    add_takeaway(s, "Embedding rotation-invariant 3D magnitudes & jerk directly inside the ONNX graph makes browser inference resilient to pocket tilt.")
    notes(s, "Slide 10 (Saurav Singh): Explain the architectural innovation: raw XYZ axes flip sign when a phone tilts 30 degrees, whereas ||a|| and ||jerk|| inside Block 1 stay invariant!")

    # ==================== SLIDE 11: STAGE 0 HAR BENCHMARK RESULTS ====================
    s = init_slide(prs, "fade")
    add_header(s, "10 · Stage 0 Experimental Results", "95.55% Clean Accuracy & +23.1 pp Heavy-Noise Resilience",
               "Evaluated on 9 completely unseen test participants (2,947 windows) across 7 sensor corruption conditions.", 11, "Saurav Singh")
    add_centered_chart(s, V2 / "light_fig1_har.png", top=1.40, height=3.74)
    add_stat(s, 0.62, 5.26, 3.86, 0.98, "95.55%", "Stacked LGBM-SVM Accuracy", "Macro F1: 95.42% (Best Overall)", C_TEAL)
    add_stat(s, 4.74, 5.26, 3.86, 0.98, "84.07% F1", "SE-ResBiGRU at 0.5σ Noise", "+23.1 pp over CNN-LSTM (61.0%)", C_BLUE)
    add_stat(s, 8.86, 5.26, 3.86, 0.98, "87.66% F1", "SE-ResBiGRU at ±30° Rotation", "+7.5 pp over CNN-LSTM (80.2%)", C_AMBER)
    add_takeaway(s, "Accurate walk-bout gating prevents sitting, stairs, or pocket jostling from corrupting downstream neurological gait biomarkers.")
    notes(s, "Slide 11 (Saurav Singh): Point to the green curve on the right chart staying above 84-91% across all corruptions while standard CNN and CNN-LSTM plunge at 0.5 sigma noise.")

    # ==================== SLIDE 12: STAGE 1 PRE-FREEZE METHODOLOGY ====================
    s = init_slide(prs, "push")
    add_header(s, "11 · Stage 1 Pre-Freeze Methodology", "Causal Prediction of Freezing-of-Gait 0.5–2.0s Before Onset",
               "Designing a strictly causal early-warning detector on UCI Daphnet (10 PD patients, 17 recordings, 61,980 windows).", 12, "Saurav Singh")
    add_card(s, 0.62, 1.54, 5.90, 2.22, "Strict Causal Windowing Protocol (Zero Future Leakage)", [
        "Every 250 ms decision step k reads ONLY past samples [k − 2.0s : k) at 64 Hz.",
        "Positive target: clinician-annotated freeze transition occurring 0.5s to 2.0s in the future (1.97% base rate).",
        "2.0s refractory window suppresses duplicate alarms; late alerts inside <0.5s get zero credit.",
    ], C_NAVY, C_CARD, body_sz=10.7)
    add_card(s, 6.82, 1.54, 5.90, 2.22, "Why Original Baselines Missed Most Freezes", [
        "Original 24-feature model looked only at 2 seconds in isolation — missing progressive pre-freeze festination.",
        "Uncalibrated inner-fold scores pushed Logistic cutoffs to 1.01, warning 0 events on half the patients.",
        "Tiny 5.9K-param Patch Transformer underfit the 1.97% imbalanced windows (only 20/211 events warned).",
    ], C_RED, C_TINT_RED, body_sz=10.7)
    add_card(s, 0.62, 3.96, 12.10, 2.22, "Our 95-Feature Causal Multi-Horizon + Super-Ensemble Upgrade", [
        "Bout-Relative Causal Drift: Compares current 2s window against strictly preceding 4s & 8s of the same continuous walk to catch sudden stride-energy collapse & freeze-band surge.",
        "Cross-Sensor Coordination + Causal EMA Smoothing: Tracks Ankle–Thigh–Trunk correlation + 3-step causal probability smoothing (t−2, t−1, t).",
        "Nested LOPO Validation: Combines Causal LightGBM + Ordered CatBoost + Multi-Scale Dilated TCN-SE + ExtraTrees under identical inner 3-fold threshold selection.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.7)
    add_takeaway(s, "Comparing the last 2 seconds against the walker's preceding 4–8 seconds captures pre-freeze festination strictly causally.")
    notes(s, "Slide 12 (Saurav Singh): Explain how pre-freeze warning works: 0.5 to 2.0 seconds ahead gives enough time for an auditory/haptic cue on a watch or earbud to help the patient step through.")

    # ==================== SLIDE 13: STAGE 1 DAPHNET FOG RESULTS ====================
    s = init_slide(prs, "fade")
    add_header(s, "12 · Stage 1 Pre-Freeze Results", "52 / 211 Freeze Episodes Warned Ahead (1.12 s Median Lead)",
               "Head-to-head comparison across 7 classical, gradient-boosted, transformer, TCN, and ensemble models.", 13, "Saurav Singh")
    add_centered_chart(s, V2 / "light_fig2_fog.png", top=1.40, height=3.74)
    add_stat(s, 0.62, 5.26, 3.86, 0.98, "52 / 211", "NeuroFoG Ensemble Hits (24.6%)", "3.7x Logistic · 2.6x Transformer", C_TEAL)
    add_stat(s, 4.74, 5.26, 3.86, 0.98, "1.12 sec", "Median Early-Warning Lead", "Time available for rhythmic cueing", C_BLUE)
    add_stat(s, 8.86, 5.26, 3.86, 0.98, "0.42 FA/m", "Causal Dilated TCN-SE", "Lowest neural false-alert rate", C_VIOLET)
    add_takeaway(s, "Our NeuroFoG Super-Ensemble detects 2.6× as many upcoming freezes as the Patch Transformer while preserving >1.1s lead time.")
    notes(s, "Slide 13 (Saurav Singh): Note both operating regimes on the right scatter plot: TCN-SE offers ultra-low false alerts (0.42/min), while NeuroFoG Ensemble maximizes warned freezes (52/211).")

    # ==================== SLIDE 14: STAGE 2 PLANTAR BIOMECHANICS (ANIMATED FOOT COP) ====================
    s = init_slide(prs, "push")
    add_header(s, "13 · Stage 2 Plantar Biomechanics (Animated)", "Unlocking All 16 Foot-Force Sensors & Center-of-Pressure",
               "Why the starter code stalled at 0.745 AUROC — and how 68 spatial-temporal foot biomarkers transformed accuracy.", 14, "Rudra Narayan Chaudhuary")
    p14 = s.shapes.add_picture(str(V2 / "anim_light_foot_cop.gif"), Inches(0.62), Inches(1.50), width=Inches(5.95))
    register_anim(s, p14)
    add_card(s, 6.82, 1.50, 5.90, 2.20, "What the Starter Baseline Threw Away", [
        "Used only the first 20 seconds of a 2-minute walk (discarding >80% of gait cycles).",
        "Used only summed Left/Right load (columns 17–18), ignoring all 16 individual heel, midfoot, and toe sensors (L1–L8, R1–R8).",
    ], C_AMBER, C_TINT_AMB, body_sz=10.8)
    add_card(s, 6.82, 3.90, 5.90, 2.30, "Top Predictive Biomarkers Discovered (68 Features)", [
        "1 · Heel Strike Impulse Share (5.6% gain) & Forefoot-to-Heel Ratio (3.9%): Captures flat-footed shuffling & weak push-off.",
        "2 · Anterior-Posterior CoP Excursion (4.7%) & Asymmetry (2.7%): Measures shortened roll-off trajectory.",
        "3 · Stance Duty Factor (3.6%), Double-Support Fraction (3.3%) & Bilateral PCI.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.6)
    add_takeaway(s, "Parkinson's blunts heel-to-toe Center-of-Pressure roll-off asymmetrically — our 68-biomarker extractor captures this directly.")
    notes(s, "Slide 14 (Rudra Narayan Chaudhuary): Point to the animated foot soles on the left: Healthy controls sweep smoothly from heel to big toe, whereas Stage-2 PD shows shortened, wobbly excursion.")

    # ==================== SLIDE 15: STAGE 2 GAITPDB RESULTS ====================
    s = init_slide(prs, "fade")
    add_header(s, "14 · Stage 2 Parkinson's Screening Results", "+11.7 pp Out-of-Hospital AUROC Jump & Mild-Stage Recall",
               "Tested on 165 subjects (93 PD across H&Y Stages 2.0, 2.5, 3.0 vs. 72 Controls) across 3 hospital protocols.", 15, "Rudra Narayan Chaudhuary")
    add_centered_chart(s, V2 / "light_fig3_gaitpdb.png", top=1.40, height=3.74)
    add_stat(s, 0.62, 5.26, 3.86, 0.98, "0.745 → 0.862", "Out-of-Hospital Protocol AUROC", "Trained on 2 clinics, tested on 3rd", C_BLUE)
    add_stat(s, 4.74, 5.26, 3.86, 0.98, "0.890 AUROC", "5-Fold Subject-Independent CV", "95% Bootstrap CI: 0.845 – 0.936", C_TEAL)
    add_stat(s, 8.86, 5.26, 3.86, 0.98, "69% / 100%", "Mild Stage 2.0 / Stage 2.5 Recall", "Stage is NEVER given as model input", C_AMBER)
    add_takeaway(s, "Even when tested on a completely unseen hospital study, AUROC jumps from 0.745 to 0.862 — catching 69% of mild Stage-2.0 cases.")
    notes(s, "Slide 15 (Rudra Narayan Chaudhuary): Highlight both bars on the left (blue = strict unseen hospital protocol, green = 5-fold subject CV reaching 0.890) and 96-100% sensitivity at Stage 2.5.")

    # ==================== SLIDE 16: STAGE 3 COGNITIVE DUAL-TASK METHODOLOGY ====================
    s = init_slide(prs, "push")
    add_header(s, "15 · Stage 3 Cognitive-Motor Methodology", "Serial-7 Dual-Task Walking as an MCI / Alzheimer's Proxy",
               "How pairing a 30-second walk with mental subtraction unmasks early cortical executive vulnerability.", 16, "Rudra Narayan Chaudhuary")
    add_card(s, 0.62, 1.54, 5.90, 2.25, "The Clinical Serial-7 Dual-Task Protocol", [
        "Walk 1 (Single-Task _01): Walk at comfortable self-selected pace along a straight hallway.",
        "Walk 2 (Dual-Task _10): Walk the same hallway while counting backwards aloud from 100 by 7s (93, 86, 79…).",
        "Dual-Task Cost: DTC(%) = 100 × (Metric_dual − Metric_single) / Metric_single.",
    ], C_VIOLET, C_TINT_VIOL, body_sz=10.8)
    add_card(s, 6.82, 1.54, 5.90, 2.25, "Clinical Evidence Linking Dual-Task Gait to Alzheimer's Risk", [
        "Yogev et al. (Eur J Neurosci) & Montero-Odasso et al. (JAMA Neurology 2017): Dual-task stride variability predicts progression from Mild Cognitive Impairment (MCI) to dementia.",
        "Healthy brains maintain rhythmic stepping automatically; vulnerable brains sacrifice gait regularity to compute.",
    ], C_BLUE, C_TINT_BLUE, body_sz=10.6)
    add_card(s, 0.62, 4.00, 12.10, 2.18, "Multi-Disease Generalization Check on PhysioNet GaitNDD (63 Subjects)", [
        "To verify our temporal stride/swing/double-support variability features detect broader neurodegeneration, we also benchmarked PhysioNet GaitNDD.",
        "Includes 4 cohorts: Healthy Controls (16), Parkinson's Disease (15), Huntington's Disease — a classic subcortical cognitive-motor dementia + chorea disorder (19), and ALS (13).",
        "Evaluated via subject-held-out 5-fold stratified cross-validation using our CatBoost + ExtraTrees + LightGBM ensemble.",
    ], C_NAVY, C_CARD, body_sz=10.8)
    add_takeaway(s, "Dual-task gait testing turns a 30-second smartphone walk into a functional stress test of attention-motor brain networks.", C_VIOLET, C_TINT_VIOL)
    notes(s, "Slide 16 (Rudra Narayan Chaudhuary): Clarify scientifically that we use dual-task cost as a validated cognitive-motor functional biomarker, and also test multi-disease GaitNDD.")

    # ==================== SLIDE 17: STAGE 3 DUAL-TASK & GAITNDD RESULTS ====================
    s = init_slide(prs, "fade")
    add_header(s, "16 · Stage 3 Cognitive & Multi-Disease Results", "+47.7% Dual-Task Variability Surge & 95.61% GaitNDD AUROC",
               "Measured on 27 paired Serial-7 walkers (PhysioNet Ga cohort) and 63 multi-disease subjects (PhysioNet GaitNDD).", 17, "Rudra Narayan Chaudhuary")
    add_centered_chart(s, V2 / "light_fig4_dualtask_ndd.png", top=1.40, height=3.74)
    add_stat(s, 0.62, 5.26, 3.86, 0.98, "+47.7% vs +11%", "Stride CV Surge Under Mental Load", "Neurological vs. Healthy Controls", C_VIOLET)
    add_stat(s, 4.74, 5.26, 3.86, 0.98, "88.9% Acc", "Dual-Task Vulnerability Screen", "AUROC: 0.857 · F1 Score: 0.913", C_BLUE)
    add_stat(s, 8.86, 5.26, 3.86, 0.98, "95.61% AUROC", "GaitNDD Multi-Disease Screen", "PD 93.3% · Huntington's 94.7%", C_TEAL)
    add_takeaway(s, "Mental load magnifies stride irregularity 4.3× more in neurological walkers (+47.7% vs +11.1%), and GaitNDD hits 95.61% AUROC.")
    notes(s, "Slide 17 (Rudra Narayan Chaudhuary): Point out the 94.7% sensitivity on Huntington's cognitive-motor disease and 93.3% on Parkinson's in GaitNDD, then hand over to Ashish.")

    # ==================== SLIDE 18: SELF-REFERENCED BASELINE & ANIMATED 16-WEEK TRACKER ====================
    s = init_slide(prs, "push")
    add_header(s, "17 · Longitudinal Alert Engine (Animated)", "Personal Baseline Calibration & Anti-False-Alarm Logic",
               "How NeuroGait tracks gradual stage shifts across weeks without alarming on one tired walk or new pair of shoes.", 18, "Ashish Kora")
    p18 = s.shapes.add_picture(str(V2 / "anim_light_tracker.gif"), Inches(0.62), Inches(1.50), width=Inches(6.10))
    register_anim(s, p18)
    add_card(s, 6.95, 1.50, 5.77, 1.46, "1 · Personal 5-Walk Calibration", [
        "Computes personal median m_i and Median Absolute Deviation MAD_i across 6 IMU-measurable timing & symmetry biomarkers.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.6)
    add_card(s, 6.95, 3.08, 5.77, 1.46, "2 · One-Sided Worsening Robust Z-Score", [
        "z_i = max(0, dir_i · (x_i − m_i) / (1.4826·MAD_i + 0.08|m_i|)), so walking faster never cancels out rising asymmetry!",
    ], C_BLUE, C_TINT_BLUE, body_sz=10.6)
    add_card(s, 6.95, 4.66, 5.77, 1.54, "3 · 3-Tier Persistence Gate", [
        "Stage 0 (<1.5σ): Stable Green  |  Stage 1 (≥1.5σ in 2 of last 4 walks): Watch Amber  |  Stage 2 (≥2.0σ in 3 of last 5): Check-up Red.",
    ], C_RED, C_TINT_RED, body_sz=10.5)
    add_takeaway(s, "Requiring drift across 3 of 5 weekly walks filters out transient fatigue, footwear changes, or sensor noise.", C_RED, C_TINT_RED)
    notes(s, "Slide 18 (Ashish Kora): Watch the animated 16-week plot on the left: Week 9 triggers an Amber Watch, and only sustained drift in Weeks 12-16 fires the Red Doctor Check-up banner.")

    # ==================== SLIDE 19: LIVE APP & SMARTWATCH COMPANION SHOWCASE ====================
    s = init_slide(prs, "fade")
    add_header(s, "18 · Complete Working Application", "NeuroGait Mobile PWA & Smartwatch Companion Console",
               "Deployed live over HTTPS on GitHub Pages — ready to install on Android, iOS, and desktop right now.", 19, "Ashish Kora")
    p19 = s.shapes.add_picture(str(V2 / "light_app_showcase.png"), Inches(0.62), Inches(1.48), width=Inches(8.15))
    register_anim(s, p19)
    add_card(s, 8.98, 1.48, 3.74, 2.30, "4 Ways to Test Live Today", [
        "● Record 30s Walk: Live phone IMU via DeviceMotion API.",
        "▶ Replay Real Walk: 22s held-out UCI smartphone walk.",
        "⇪ Upload CSV: Any 50–100 Hz accelerometer trace.",
        "◎ Cohort Profiles: Healthy, Mild H&Y 2, Mod H&Y 3, Dual-Task.",
    ], C_NAVY, C_CARD, body_sz=10.2)
    add_card(s, 8.98, 3.94, 3.74, 2.26, "Patient & Doctor Workflow", [
        "Animated 0–3 Change Gauge + Wrist Complication Ring.",
        "Interactive Step 3 Serial-7 Dual-Task Walk Comparator.",
        "1-Click CSV Trend Export for Neurologist / GP consultation.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.4)
    add_takeaway(s, "Live demo URL: souvikdevloper.github.io/motionlab-har/warning.html — works on any smartphone browser in the room!")
    notes(s, "Slide 19 (Ashish Kora): Invite the judges to scan or open the live GitHub Pages link on their own phones or watch our live browser demonstration.")

    # ==================== SLIDE 20: ENGINEERING QUALITY, BUG FIXES & LATENCY ====================
    s = init_slide(prs, "push")
    add_header(s, "19 · Systems Engineering & Quality Assurance", "ONNX Parity, Sub-2ms Edge Latency & Repository Fixes",
               "Every component from Python 3.10 training scripts to browser WebAssembly workers is unit-tested and verified.", 20, "Ashish Kora")
    add_table_box(
        s, 0.62, 1.54, 12.10, 2.95,
        ["Deployed ONNX / Module", "Input Tensor", "Serialized Size", "PyTorch↔ONNX Max Err", "Median Browser Latency", "Status"],
        [
            ["neuro_gait_biomarker.onnx", "[Batch, 6] IMU Timing", "15.6 KiB", "1.88 × 10⁻⁷", "< 0.4 ms (WASM)", "Verified"],
            ["se_resbigru.onnx (Physics)", "[Batch, 128, 6] IMU", "862.7 KiB", "3.58 × 10⁻⁷", "1.8 ms (WASM)", "Verified"],
            ["cnn_lstm / aug / cnn / lstm", "[Batch, 128, 6] IMU", "46 – 117 KiB", "< 5.0 × 10⁻⁷", "0.6 – 1.2 ms", "Verified"],
            ["gait-features.js + sw.js", "50 Hz 3-Axis Accel", "6.2 KiB ES6", "Node + Browser Tested", "< 3.0 ms / 30s walk", "Offline PWA"],
        ],
        [2.65, 2.05, 1.55, 2.05, 2.15, 1.65],
        highlight_rows=(0, 1)
    )
    add_card(s, 0.62, 4.68, 5.90, 1.52, "Critical Bugs Resolved From Starter Repo", [
        "Fixed PEP-646 subscript unpacking & hashlib crashes on Python 3.10.",
        "Fixed NaN loss division in multi-head masked protocol holdouts & guarded null ensemble footprint cells in app.js.",
    ], C_AMBER, C_TINT_AMB, body_sz=10.5)
    add_card(s, 6.82, 4.68, 5.90, 1.52, "Automated Test Suite (100% Passing)", [
        "9 Python unit tests verify strict causal feature isolation, refractory budgeting, Wilson CIs, and Transformer gradients + JS syntax checks.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.5)
    add_takeaway(s, "Total deployed NeuroGait biomarker engine is just 15.6 KiB — small enough to run inside a smartwatch microcontroller.")
    notes(s, "Slide 20 (Ashish Kora): Highlight engineering craftsmanship: 1.88e-7 ONNX numerical precision, 15.6 KiB model size, offline Service Worker caching, and 100% unit test pass rate.")

    # ==================== SLIDE 21: CLINICAL LIMITATIONS & PHASE-2 HOSPITAL ROADMAP ====================
    s = init_slide(prs, "fade")
    add_header(s, "20 · Scientific Honesty & Future Roadmap", "Transparent Clinical Boundaries & Phase-2 Hospital Study",
               "Addressing key medical & regulatory questions proactively with rigorous scientific integrity.", 21, "Ashish Kora")
    add_card(s, 0.62, 1.52, 5.90, 4.68, "Honest Boundaries Reported Openly in App", [
        "1 · Post-Diagnosis Training Data: Public datasets (GaitPDB, Daphnet, GaitNDD) compare diagnosed patients vs. controls; proving pre-diagnosis lead time requires prospective follow-up.",
        "2 · Executive Dual-Task Proxy ≠ Alzheimer's Pathology: Serial-7 dual-task cost detects cognitive-motor attention strain (MCI risk marker), not amyloid/tau biomarkers.",
        "3 · Sensor Domain Alignment: Our browser ONNX engine restricts inputs strictly to the 6 dimensionless timing/symmetry features measurable on a single phone/watch.",
        "4 · Triage Aid Only: Recommends a clinical visit; never outputs a medical diagnosis or medication advice.",
    ], C_AMBER, C_TINT_AMB, body_sz=10.5)
    add_card(s, 6.82, 1.52, 5.90, 4.68, "Phase-2 Clinical & Engineering Roadmap", [
        "1 · Native WatchOS (CMMotionManager) & WearOS Background Daemon: Passive daily bout harvesting plus 4–6 Hz resting hand-tremor detector.",
        "2 · Multi-Modal Prodromal Fusion: Combine gait rhythm + voice sustained-vowel jitter + touchscreen finger-tapping speed.",
        "3 · Prospective 24-Month Neurology Cohort: Partner with movement-disorder & memory clinics (PPMI / UK Biobank transfer learning) with clinician-adjudicated conversion endpoints.",
        "4 · HL7 FHIR Physician Dashboard: Longitudinal percentile charts integrated into hospital EHR workflows.",
    ], C_NAVY, C_TINT_BLUE, body_sz=10.5)
    add_takeaway(s, "Clear separation between measured evidence today and prospective clinical validation tomorrow makes NeuroGait medically credible.")
    notes(s, "Slide 21 (Ashish Kora): Judges always test if students overclaim medical diagnosis. This slide proactively answers every clinical validity question with maturity.")

    # ==================== SLIDE 22: CONCLUSION, TEAM CREDITS & Q&A ====================
    s = init_slide(prs, "push")
    add_header(s, "21 · Conclusion & Live Demonstration", "Turning Everyday Steps Into Early Neurological Care",
               "Summary of achievements, live demo links, and open floor for questions from the evaluation panel.", 22, "All Team Members")
    add_card(s, 0.62, 1.52, 7.15, 3.25, "Four Core Contributions Delivered", [
        "1 · Stage 0 Gatekeeper: 95.55% UCI HAR accuracy + orientation-resilient SE-ResBiGRU-Attn ONNX (+23.1 pp noise F1, +7.5 pp rotation F1).",
        "2 · Stage 1 Pre-Freeze Warning: 52/211 episodes warned 1.12s before freeze onset (3.7× Logistic, 2.6× Patch Transformer).",
        "3 · Stage 2 & 3 Neuro Screening: +11.7 pp Out-of-Hospital PD AUROC jump (0.862 OOP / 0.890 CV5), 88.9% Dual-Task Cognitive Screen, and 95.61% Multi-Disease GaitNDD AUROC.",
        "4 · Complete Installable Product: Zero-cloud ONNX WebAssembly PWA + Smartwatch UI + 16-week personal drift tracker.",
    ], C_TEAL, C_TINT_TEAL, body_sz=10.6)

    add_card(s, 8.00, 1.52, 4.72, 3.25, "Project Team & Mentorship", [
        "Souvik Ghosh",
        "Soumen Maity",
        "Saurav Singh",
        "Rudra Narayan Chaudhuary",
        "Ashish Kora",
        f"Mentor: {MENTOR}",
        "CST · IIEST Shibpur",
    ], C_NAVY, C_CARD, body_sz=10.8)

    add_card(s, 0.62, 4.96, 12.10, 1.26, "Live Interactive Links — Ready for Demonstration Right Now", [
        "Health Tracker PWA:  https://souvikdevloper.github.io/motionlab-har/warning.html   |   IMU Lab:  https://souvikdevloper.github.io/motionlab-har/",
        "Source Code & Models:  https://github.com/souvikDevloper/motionlab-har",
    ], C_BLUE, C_TINT_BLUE, body_sz=10.8)
    add_takeaway(s, "Thank You, Respected Judges & Prof. Soumen Mallik! We welcome your questions and invite you to try the live demo.", C_NAVY, C_CARD)
    notes(s, "Slide 22 (All Team Members): Thank the judges and Prof. Soumen Mallik, keep the live NeuroGait PWA open in the browser tab, and invite questions!")

    # Apply staggered OpenXML entrance animations to every slide!
    for sld in prs.slides:
        apply_entrance_animations(sld)

    out_repo = REPO / "NeuroGait_Early_Warning_Final_Presentation.pptx"
    out_dl = Path(r"c:\Users\SOUVIK\Downloads\NeuroGait_Early_Warning_Final_Presentation.pptx")
    prs.save(str(out_repo))
    shutil.copy2(out_repo, out_dl)
    print(f"Successfully built {len(prs.slides)}-slide animated presentation:\n  -> {out_repo}\n  -> {out_dl}")


if __name__ == "__main__":
    build()
