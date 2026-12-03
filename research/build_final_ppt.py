"""Build the 14-slide widescreen animated PowerPoint presentation:
  - c:/Users/SOUVIK/Downloads/motionlab-har/NeuroGait_Early_Warning_Final_Presentation.pptx
  - c:/Users/SOUVIK/Downloads/NeuroGait_Early_Warning_Final_Presentation.pptx

Features:
- Widescreen 16:9 (13.333" x 7.5") dark-luxury medical-AI aesthetic (#0B1E25, #122E38, #80D8B4, #38BDF8, #F59E0B)
- Embedded live looping Animated GIF diagrams (pipeline flow, multi-stage waveforms, 16-week baseline alert timeline)
- Custom 3D medical & wearable renders + 300-DPI benchmark charts + custom vector UI mockup diagram
- Smooth OpenXML Fade/Push slide transitions + comprehensive Viva Speaker Notes on every slide
"""
from __future__ import annotations

import shutil
from pathlib import Path
from lxml import etree

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs" / "assets"
PPT_ASSETS = REPO / "docs" / "ppt_assets"
IIEST_LOGO = Path(r"c:\Users\SOUVIK\Downloads\IIESTLogoTransparent.png")

C_BG = RGBColor(11, 30, 37)        # #0B1E25
C_CARD = RGBColor(18, 46, 56)      # #122E38
C_CARD2 = RGBColor(14, 36, 44)     # #0E242C
C_LINE = RGBColor(36, 75, 87)      # #244B57
C_INK = RGBColor(236, 246, 245)    # #ECF6F5
C_MUTED = RGBColor(152, 184, 189)  # #98B8BD
C_MINT = RGBColor(128, 216, 180)   # #80D8B4
C_CYAN = RGBColor(56, 189, 248)    # #38BDF8
C_AMBER = RGBColor(245, 158, 11)   # #F59E0B
C_CORAL = RGBColor(242, 103, 90)   # #F2675A
C_VIOLET = RGBColor(167, 139, 250) # #A78BFA
C_DARK = RGBColor(7, 22, 27)

FONT = "Segoe UI"


def make_app_showcase_graphic(dest: Path):
    """Render a crisp 1600x900 high-DPI composite UI showcase of the NeuroGait Phone PWA + Smartwatch UI."""
    W, H = 1600, 920
    img = Image.new("RGB", (W, H), (11, 30, 37))
    draw = ImageDraw.Draw(img)

    def fnt(sz, bold=False):
        for candidate in (
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        ):
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, sz)
        return ImageFont.load_default()

    # Left: Desktop / Mobile PWA Console Frame
    draw.rounded_rectangle((36, 34, 1065, 886), radius=30, fill=(16, 42, 52), outline=(42, 88, 102), width=3)
    draw.rounded_rectangle((36, 34, 1065, 92), radius=30, fill=(12, 31, 39))
    for i, col in enumerate(((242, 103, 90), (245, 158, 11), (128, 216, 180))):
        draw.ellipse((64 + i * 26, 54, 80 + i * 26, 70), fill=col)
    draw.text((160, 50), "NeuroGait · Installable PWA Health Tracker  (localhost:8000/warning.html)", fill=(152, 184, 189), font=fnt(20, True))

    # Gauge + Risk Bars Section inside App
    draw.rounded_rectangle((68, 118, 1033, 455), radius=22, fill=(13, 34, 42), outline=(34, 72, 84), width=2)
    draw.text((96, 138), "STEP 1 · ON-DEVICE GAIT CHECK  (30s WALK · WASM ONNX)", fill=(128, 216, 180), font=fnt(17, True))
    # Semi-circle gauge
    draw.arc((105, 195, 335, 425), start=180, end=360, fill=(35, 68, 78), width=22)
    draw.arc((105, 195, 335, 425), start=180, end=312, fill=(245, 158, 11), width=22)
    draw.text((168, 268), "1.84", fill=(236, 246, 245), font=fnt(48, True))
    draw.text((130, 332), "Movement Change Index", fill=(152, 184, 189), font=fnt(17))
    draw.text((146, 360), "Moderate Drift · Stage 2", fill=(245, 158, 11), font=fnt(18, True))

    bars = [
        ("Parkinsonian Motor Rhythm Risk", 0.74, (245, 158, 11), "74%"),
        ("Cognitive Dual-Task Variability", 0.68, (167, 139, 250), "68%"),
        ("Stride CV vs Personal Baseline", 0.81, (56, 189, 248), "1.9x"),
    ]
    for idx, (lbl, frac, col, txt) in enumerate(bars):
        y0 = 205 + idx * 74
        draw.text((385, y0 - 6), lbl, fill=(224, 240, 239), font=fnt(20, True))
        draw.rounded_rectangle((385, y0 + 26, 930, y0 + 46), radius=10, fill=(28, 58, 68))
        draw.rounded_rectangle((385, y0 + 26, 385 + int(545 * frac), y0 + 46), radius=10, fill=col)
        draw.text((948, y0 + 18), txt, fill=col, font=fnt(22, True))

    # Bottom inside App: Alert Banner + Trend Mini-Plot
    draw.rounded_rectangle((68, 480, 1033, 854), radius=22, fill=(13, 34, 42), outline=(34, 72, 84), width=2)
    draw.rounded_rectangle((94, 504, 1007, 578), radius=14, fill=(61, 23, 20), outline=(242, 103, 90), width=2)
    draw.text((116, 514), "ALERT — CHECK-UP ADVISED: Persistent Drift in 3 of Last 5 Weekly Walks", fill=(255, 214, 208), font=fnt(20, True))
    draw.text((116, 544), "Exported 16-week biomarker CSV ready for GP / Neurologist / Memory Clinic review.", fill=(224, 196, 192), font=fnt(16))

    # Mini trend curve
    pts_y = [790, 782, 795, 785, 788, 775, 764, 730, 698, 712, 682, 650, 636, 642, 618, 605]
    pts_x = [120 + i * 56 for i in range(16)]
    draw.line([(105, 670), (995, 670)], fill=(242, 103, 90), width=2)
    for i in range(len(pts_x) - 1):
        draw.line([(pts_x[i], pts_y[i]), (pts_x[i + 1], pts_y[i + 1])], fill=(56, 189, 248), width=5)
    for x, y in zip(pts_x, pts_y):
        c = (128, 216, 180) if y > 720 else ((245, 158, 11) if y > 665 else (242, 103, 90))
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=c, outline=(11, 30, 37), width=2)

    # Right: Apple Watch / WearOS Companion Hardware Mockup
    draw.rounded_rectangle((1175, 40, 1465, 155), radius=24, fill=(28, 52, 60))   # top strap
    draw.rounded_rectangle((1175, 765, 1465, 880), radius=24, fill=(28, 52, 60))  # bottom strap
    draw.rounded_rectangle((1115, 130, 1525, 790), radius=92, fill=(36, 68, 78), outline=(92, 142, 156), width=5)
    draw.rounded_rectangle((1525, 275, 1544, 365), radius=8, fill=(92, 142, 156))  # digital crown
    draw.rounded_rectangle((1142, 158, 1498, 762), radius=74, fill=(6, 16, 20), outline=(28, 60, 70), width=3)

    draw.text((1182, 194), "NEUROGAIT OS", fill=(128, 216, 180), font=fnt(20, True))
    draw.text((1402, 194), "LIVE", fill=(56, 189, 248), font=fnt(20, True))
    draw.ellipse((1210, 255, 1430, 475), outline=(242, 103, 90), width=14)
    draw.text((1246, 332), "STAGE 2", fill=(242, 103, 90), font=fnt(34, True))
    draw.text((1242, 378), "Persistent Drift", fill=(180, 205, 208), font=fnt(20))

    draw.rounded_rectangle((1172, 505, 1468, 612), radius=22, fill=(16, 38, 46))
    draw.text((1196, 520), "Cadence: 106 spm   |   CV: 6.4%", fill=(236, 246, 245), font=fnt(18, True))
    draw.text((1196, 556), "Dual-Task Cost: +42% surge", fill=(167, 139, 250), font=fnt(18, True))

    draw.rounded_rectangle((1172, 636, 1468, 712), radius=26, fill=(242, 103, 90))
    draw.text((1224, 658), "+ Book Check-up", fill=(12, 22, 26), font=fnt(23, True))

    img.save(dest, quality=95)


def add_bg(slide):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_BG
    bg.line.fill.background()
    # Subtle top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_MINT
    bar.line.fill.background()


def add_transition(slide, kind="fade"):
    """Inject smooth OpenXML slide transition so PowerPoint animates between every slide."""
    sld = slide._element
    ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    existing = sld.find(f"{{{ns}}}transition")
    if existing is not None:
        sld.remove(existing)
    tr = etree.Element(f"{{{ns}}}transition", spd="med", advClick="1")
    if kind == "push":
        etree.SubElement(tr, f"{{{ns}}}push", dir="l")
    else:
        etree.SubElement(tr, f"{{{ns}}}fade", thruBlk="0")
    sld.append(tr)


def add_text(slide, left, top, width, height, text, size=16, color=C_INK, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_header(slide, section_tag: str, title: str, subtitle: str | None = None, slide_num: int = 1):
    add_text(slide, 0.55, 0.28, 9.0, 0.3, section_tag.upper(), size=10.5, color=C_MINT, bold=True)
    add_text(slide, 0.55, 0.55, 12.1, 0.58, title, size=25, color=C_INK, bold=True)
    if subtitle:
        add_text(slide, 0.55, 1.12, 12.1, 0.42, subtitle, size=13, color=C_MUTED)
    # Footer
    add_text(slide, 0.55, 7.12, 9.5, 0.28, "NeuroGait · Wearable Early-Warning System for Parkinson's & Cognitive-Motor Decline  |  Souvik Ghosh", size=9.5, color=C_MUTED)
    add_text(slide, 11.8, 7.12, 1.0, 0.28, f"{slide_num:02d} / 14", size=9.5, color=C_MINT, bold=True, align=PP_ALIGN.RIGHT)


def add_card(slide, left, top, width, height, title=None, bullets=None, accent=C_MINT, title_size=14, body_size=11.8):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = C_CARD
    sh.line.color.rgb = C_LINE
    sh.line.width = Pt(1.2)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.14), Inches(0.06), Inches(max(0.25, height - 0.28)))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    y_cur = top + 0.14
    if title:
        add_text(slide, left + 0.20, y_cur, width - 0.30, 0.36, title, size=title_size, color=accent, bold=True)
        y_cur += 0.38
    if bullets:
        tb = slide.shapes.add_textbox(Inches(left + 0.20), Inches(y_cur), Inches(width - 0.30), Inches(height - (y_cur - top) - 0.10))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(1)
        for idx, b in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(5)
            r = p.add_run()
            r.text = "•  " + b
            r.font.name = FONT
            r.font.size = Pt(body_size)
            r.font.color.rgb = C_INK
    return sh


def add_kpi(slide, left, top, width, height, big: str, label: str, sub: str = "", accent=C_MINT):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = C_CARD2
    sh.line.color.rgb = accent
    sh.line.width = Pt(1.4)
    add_text(slide, left + 0.16, top + 0.10, width - 0.32, 0.52, big, size=25, color=accent, bold=True)
    add_text(slide, left + 0.16, top + 0.62, width - 0.32, 0.32, label, size=11.5, color=C_INK, bold=True)
    if sub:
        add_text(slide, left + 0.16, top + 0.92, width - 0.32, 0.34, sub, size=9.8, color=C_MUTED)


def set_notes(slide, text: str):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_deck():
    app_preview = PPT_ASSETS / "app_live_showcase.png"
    make_app_showcase_graphic(app_preview)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------- SLIDE 1: HERO COVER ----------------
    s1 = prs.slides.add_slide(blank)
    add_bg(s1)
    add_transition(s1, "fade")
    s1.shapes.add_picture(str(ASSETS / "neurogait_hero.jpg"), Inches(6.25), Inches(0.55), width=Inches(6.65))
    if IIEST_LOGO.exists():
        s1.shapes.add_picture(str(IIEST_LOGO), Inches(0.58), Inches(0.42), height=Inches(0.78))
        add_text(s1, 1.50, 0.52, 4.5, 0.55, "FINAL CAPSTONE PROJECT\nWEARABLE DIGITAL BIOMARKERS & EDGE AI", size=10.5, color=C_MINT, bold=True)
    else:
        add_text(s1, 0.58, 0.52, 5.5, 0.45, "FINAL CAPSTONE PROJECT · WEARABLE EDGE AI", size=11, color=C_MINT, bold=True)

    add_text(s1, 0.58, 1.48, 5.65, 1.85, "NeuroGait:\nEarly-Warning Gait\nIntelligence System", size=37, color=C_INK, bold=True)
    add_text(s1, 0.58, 3.55, 5.55, 1.15,
             "Continuous smartphone & smartwatch sensor tracking that learns a person's movement baseline, detects mild stage-by-stage motor & cognitive-gait drift, and triggers timely doctor check-ups.",
             size=13.5, color=C_MUTED)

    add_kpi(s1, 0.58, 4.92, 1.78, 1.22, "95.55%", "Activity Gatekeeper", "UCI HAR Held-Out", C_MINT)
    add_kpi(s1, 2.48, 4.92, 1.78, 1.22, "0.890", "Parkinson's AUROC", "+11.7 pp OOP Jump", C_CYAN)
    add_kpi(s1, 4.38, 4.92, 1.78, 1.22, "95.61%", "Multi-Disease NDD", "PhysioNet GaitNDD", C_AMBER)

    add_text(s1, 0.58, 6.45, 5.8, 0.65, "Presented by:  Souvik Ghosh\nInstallable Web/Mobile PWA · Apple Watch Companion · 100% Private On-Device ONNX", size=12, color=C_INK, bold=True)
    set_notes(s1, "Welcome the panel. Introduce NeuroGait: an installable health-tracker style early-warning system that monitors everyday walking kinematics from phone/watch sensors to flag persistent mild movement changes linked to Parkinson's and cognitive-motor decline so users visit a doctor early.")

    # ---------------- SLIDE 2: CLINICAL PROBLEM ----------------
    s2 = prs.slides.add_slide(blank)
    add_bg(s2); add_transition(s2, "push")
    add_header(s2, "01 · Clinical Motivation", "Why Movement Is an Early Window Into Brain Health",
               "Parkinson's and Alzheimer's evolve silently over years in prodromal stages — long before patients book a neurology clinic visit.", 2)
    s2.shapes.add_picture(str(ASSETS / "brain_gait_biomarkers.jpg"), Inches(0.55), Inches(1.68), width=Inches(6.05))
    add_card(s2, 6.82, 1.68, 5.95, 1.62, "The Late-Diagnosis Crisis", [
        "60–70% of substantia nigra dopaminergic neurons are already lost by the time clinical Parkinson's motor diagnosis occurs.",
        "Subtle gait slowing & dual-task stride variability appear 5–7 years before clinical dementia (Montero-Odasso et al., JAMA Neurology).",
    ], C_CORAL)
    add_card(s2, 6.82, 3.46, 5.95, 1.68, "Two Distinct Brain-to-Gait Pathways", [
        "Subcortical Basal Ganglia (Parkinson's): Disrupts automatic stride rhythm, bilateral arm/foot symmetry, push-off force & triggers 3–8 Hz freeze oscillations.",
        "Hippocampal–Prefrontal Cortex (Cognitive / Alzheimer's Continuum): Walking while thinking ('dual-tasking') overloads executive attention, spiking stride variability.",
    ], C_MINT)
    add_card(s2, 6.82, 5.30, 5.95, 1.55, "Our Core Goal: Early Triage, Not Self-Diagnosis", [
        "Like a heart-rhythm watch notification: passively track personal gait stages and alert the user to see a neurologist when mild changes persist.",
    ], C_CYAN)
    set_notes(s2, "Explain why gait is called the 'sixth vital sign'. Both basal ganglia motor circuits (Parkinson's) and prefrontal-hippocampal executive circuits (Alzheimer's/MCI) govern walking rhythm.")

    # ---------------- SLIDE 3: WEARABLE PRODUCT ECOSYSTEM ----------------
    s3 = prs.slides.add_slide(blank)
    add_bg(s3); add_transition(s3, "fade")
    add_header(s3, "02 · Product Vision", "From Everyday Health Tracker to Clinical Check-up Alert",
               "Designed for consumer smartphones (Play Store / iOS PWA), smartwatches (Apple Watch / WearOS), and smart insoles.", 3)
    s3.shapes.add_picture(str(ASSETS / "wearable_ecosystem.jpg"), Inches(6.65), Inches(1.68), width=Inches(6.12))
    add_card(s3, 0.55, 1.68, 5.88, 1.65, "1 · Seamless Sensor Collection (50–100 Hz)", [
        "Captures 3-axis accelerometer + 3-axis gyroscope streams during natural 30-second straight walks via DeviceMotion API or wearable sync.",
        "Automatically resamples irregular phone sampling rates and normalizes gravity units.",
    ], C_MINT)
    add_card(s3, 0.55, 3.48, 5.88, 1.65, "2 · Stage-Aware Movement Screening", [
        "Separates clean walking bouts from daily activities (sitting, stairs, lying) before extracting 12–68 biomechanical & spectral gait biomarkers.",
        "Evaluates single-task rhythm AND cognitive dual-task (walk + serial-7 subtraction) cost.",
    ], C_CYAN)
    add_card(s3, 0.55, 5.28, 5.88, 1.60, "3 · Persistent Drift → Doctor Check-up Advisory", [
        "Compares every walk against the user's OWN 5-walk baseline. Alerts fire only when drift persists across multiple weeks — preventing single-walk false alarms.",
    ], C_AMBER)
    set_notes(s3, "Walk through the user journey: installable mobile/watch app -> 30-second walk capture -> personalized baseline tracking -> actionable neurology check-up alert with downloadable CSV report.")

    # ---------------- SLIDE 4: ANIMATED SYSTEM ARCHITECTURE ----------------
    s4 = prs.slides.add_slide(blank)
    add_bg(s4); add_transition(s4, "push")
    add_header(s4, "03 · System Architecture (Animated)", "End-to-End Private On-Device Edge-AI Pipeline",
               "All deep neural & biomarker inference executes locally inside a browser WebAssembly Worker — zero health data leaves the device.", 4)
    s4.shapes.add_picture(str(PPT_ASSETS / "anim_pipeline_flow.gif"), Inches(0.55), Inches(1.62), width=Inches(12.22))
    add_card(s4, 0.55, 5.02, 3.92, 1.88, "Edge ONNX Runtime Web", [
        "5 HAR neural models + Multi-Head NeuroGait Biomarker Engine compiled to ONNX opset 17.",
        "Sub-2 ms inference latency in non-blocking Web Worker with offline Service Worker cache.",
    ], C_MINT, body_size=11.0)
    add_card(s4, 4.70, 5.02, 3.92, 1.88, "Multi-Domain ML Research Suite", [
        "Benchmarked 9 activity models, 7 causal freeze-warning models, and 7 multi-stage clinical classifiers.",
        "Bit-accurate PyTorch-to-ONNX parity verified (< 1e-6 max error).",
    ], C_CYAN, body_size=11.0)
    add_card(s4, 8.85, 5.02, 3.92, 1.88, "Play Store & Watch Ready PWA", [
        "Web App Manifest + Service Worker installable on Android (TWA) & iOS Home Screen.",
        "Includes live Smartwatch Wrist Complication UI & Doctor CSV export.",
    ], C_VIOLET, body_size=11.0)
    set_notes(s4, "Point out the live animated pipeline at the top of the slide: raw 50 Hz IMU -> SE-ResBiGRU Gatekeeper -> Biomarker Extractor -> Personal Baseline Drift -> Clinical Triage.")

    # ---------------- SLIDE 5: ANIMATED BIOMECHANICAL SIGNATURES ----------------
    s5 = prs.slides.add_slide(blank)
    add_bg(s5); add_transition(s5, "fade")
    add_header(s5, "04 · Movement Physics (Animated)", "How Mild Neurological Stages Transform the Gait Waveform",
               "Comparing clean healthy locomotion against early Parkinsonian motor asymmetry/tremor and cognitive dual-task breakdown.", 5)
    s5.shapes.add_picture(str(PPT_ASSETS / "anim_stage_waveforms.gif"), Inches(0.55), Inches(1.65), width=Inches(7.45))
    add_card(s5, 8.22, 1.65, 4.55, 1.62, "Stage 0 · Healthy Baseline", [
        "Consistent stride period (~1.07 s), low stride-time CV (~2.5–5%), symmetric left-right heel strike & toe push-off.",
    ], C_MINT, body_size=11.2)
    add_card(s5, 8.22, 3.42, 4.55, 1.72, "Parkinson's Motor Signature", [
        "Reduced Center-of-Pressure excursion, asymmetric swing timing, festination, and power surge in Moore's 3–8 Hz Freeze Band.",
    ], C_AMBER, body_size=11.2)
    add_card(s5, 8.22, 5.28, 4.55, 1.65, "Cognitive Dual-Task (MCI/AD Proxy)", [
        "Under mental arithmetic (Serial-7), cortical resource competition causes a +47.7% surge in stride-time variability & phase error.",
    ], C_VIOLET, body_size=11.2)
    set_notes(s5, "This animated diagram illustrates the three physical movement regimes our feature extractors target: rhythmic cadence, 3-8 Hz locomotor freeze/tremor ratio, and cognitive-load stride irregularity.")

    # ---------------- SLIDE 6: CLINICAL DATASETS & RIGOR ----------------
    s6 = prs.slides.add_slide(blank)
    add_bg(s6); add_transition(s6, "push")
    add_header(s6, "05 · Datasets & Leak-Free Protocol", "Four Public Clinical Cohorts · Strict Participant & Hospital Holdouts",
               "Every dataset is SHA-256 checksum verified, and zero windows from any test participant ever appear in training or threshold tuning.", 6)
    add_card(s6, 0.55, 1.68, 5.95, 2.38, "1 · UCI HAR Smartphone IMU (Activity Gatekeeper)", [
        "30 participants · 10,299 windows (2.56 s @ 50 Hz, 6-axis Accel + Gyro).",
        "Split: 16 fit subjects, 5 validation subjects, 9 held-out official test subjects.",
        "Evaluated under 7 corruptions: Gaussian noise (0.1–0.5σ), 3D rotations (±15°, ±30°), 10% dropout.",
    ], C_MINT)
    add_card(s6, 6.82, 1.68, 5.95, 2.38, "2 · UCI Daphnet Freezing of Gait (Pre-Event Warning)", [
        "10 Parkinson's patients · 17 recordings · 61,980 causal windows (64 Hz ankle, thigh, trunk).",
        "Task: Predict freeze onset 0.5–2.0 s BEFORE it starts using strictly past samples.",
        "Nested Leave-One-Participant-Out + 3-fold inner threshold selection (≤1 false alert/min budget).",
    ], C_CYAN)
    add_card(s6, 0.55, 4.28, 5.95, 2.55, "3 · PhysioNet GaitPDB v1.0 (PD Stages + Cognitive Dual-Task)", [
        "165 evaluable subjects (93 PD across Hoehn & Yahr Stages 2.0, 2.5, 3.0 + 72 Controls).",
        "16 plantar force sensors @ 100 Hz across 3 independent hospital studies (Ga, Ju, Si).",
        "Includes 27 paired Dual-Task walks (_01 normal vs _10 Serial-7 mental subtraction).",
    ], C_AMBER)
    add_card(s6, 6.82, 4.28, 5.95, 2.55, "4 · PhysioNet GaitNDD v1.0 (Multi-Disease Neuro Screening)", [
        "63 evaluable subjects: Healthy Controls (16) vs Parkinson's (15), Huntington's cognitive-motor disease (19), and ALS (13).",
        "Evaluated with subject-independent 5-fold stratified cross-validation & 95% bootstrap CIs.",
    ], C_VIOLET)
    set_notes(s6, "Emphasize scientific rigor: strict participant-independent and out-of-hospital validation prevents inflated accuracy from person-specific walking quirks.")

    # ---------------- SLIDE 7: STAGE 0 HAR RESULTS ----------------
    s7 = prs.slides.add_slide(blank)
    add_bg(s7); add_transition(s7, "fade")
    add_header(s7, "06 · Benchmark 1 — Activity Gatekeeper", "95.55% Clean Accuracy & Orientation-Invariant Deep ONNX Model",
               "New physics-informed SE-ResBiGRU-Attn computes 3D vector magnitudes & jerk inside the ONNX graph to survive tilted phones/watches.", 7)
    s7.shapes.add_picture(str(PPT_ASSETS / "fig1_har_robustness.png"), Inches(0.55), Inches(1.58), width=Inches(12.22))
    add_kpi(s7, 0.55, 6.02, 3.90, 0.98, "95.55% Acc", "Stacked LightGBM-SVM Ensemble (Macro F1 95.42%)", "", C_MINT)
    add_kpi(s7, 4.70, 6.02, 3.90, 0.98, "+23.1 pp F1", "SE-ResBiGRU Gain vs CNN-LSTM at 0.5σ Noise", "", C_CYAN)
    add_kpi(s7, 8.85, 6.02, 3.92, 0.98, "+7.5 pp F1", "SE-ResBiGRU Gain under ±30° 3D Rotation (87.7%)", "", C_AMBER)
    set_notes(s7, "Explain why robustness matters on real phones and watches: users carry phones at tilted angles and noisy pockets. Computing rotation-invariant 3D magnitudes and jerk inside SE-ResBiGRU boosts ±30° rotation F1 by +7.5 points and heavy noise F1 by +23.1 points.")

    # ---------------- SLIDE 8: STAGE 1 DAPHNET FOG RESULTS ----------------
    s8 = prs.slides.add_slide(blank)
    add_bg(s8); add_transition(s8, "push")
    add_header(s8, "07 · Benchmark 2 — Acute Pre-Freeze Warning", "Predicting Freezing-of-Gait Episodes 0.5–2.0 Seconds Ahead",
               "95 multi-scale causal features (Moore's 3–8 Hz Freeze Index, 4s/8s bout context & cross-sensor coordination) + Causal Super-Ensemble.", 8)
    s8.shapes.add_picture(str(PPT_ASSETS / "fig4_daphnet_biomarkers.png"), Inches(0.55), Inches(1.58), width=Inches(12.22))
    add_kpi(s8, 0.55, 6.02, 3.90, 0.98, "52 / 211", "Freeze Onsets Warned Early (3.7× Logistic, 2.6× Transformer)", "", C_MINT)
    add_kpi(s8, 4.70, 6.02, 3.90, 0.98, "1.12 sec", "Median Advance Warning Lead Before Freeze Starts", "", C_CYAN)
    add_kpi(s8, 8.85, 6.02, 3.92, 0.98, "0.42 FA/m", "Lowest Neural False-Alert Rate (Causal TCN-SE)", "", C_VIOLET)
    set_notes(s8, "Highlight that predicting a freeze BEFORE it starts on an unseen patient is an extreme 1.97% positive-rate causal problem. Our 95-feature NeuroFoG Ensemble warns 52/211 events with 1.12s median lead, outperforming both Logistic Regression (8-14) and the Patch Transformer (20).")

    # ---------------- SLIDE 9: STAGE 2 GAITPDB PARKINSON'S RESULTS ----------------
    s9 = prs.slides.add_slide(blank)
    add_bg(s9); add_transition(s9, "fade")
    add_header(s9, "08 · Benchmark 3 — Parkinson's & Stage Detection", "+11.7 pp Out-of-Hospital AUROC Jump & Mild-Stage Sensitivity",
               "Unlocking all 16 plantar pressure sensors (Center-of-Pressure trajectory, bilateral Phase Coordination Index & push-off asymmetry).", 9)
    s9.shapes.add_picture(str(PPT_ASSETS / "fig2_gaitpdb_stages.png"), Inches(0.55), Inches(1.58), width=Inches(12.22))
    add_kpi(s9, 0.55, 6.02, 3.90, 0.98, "0.745 → 0.862", "Strict Out-of-Protocol Hospital AUROC (+11.7 pp)", "", C_CYAN)
    add_kpi(s9, 4.70, 6.02, 3.90, 0.98, "0.890 AUROC", "5-Fold Subject-Independent CV (95% CI: 0.845–0.936)", "", C_MINT)
    add_kpi(s9, 8.85, 6.02, 3.92, 0.98, "69% / 100%", "Sensitivity at Mild H&Y Stage 2.0 (69%) & Stage 2.5 (100%)", "", C_AMBER)
    set_notes(s9, "This is our biggest leap over the broken baseline: instead of using only 20 seconds of total foot force (0.745 AUROC), modeling full 16-sensor plantar Center-of-Pressure excursion, heel-to-forefoot impulse ratio, and Phase Coordination Index lifts out-of-hospital AUROC to 0.862 and 5-fold subject AUROC to 0.890!")

    # ---------------- SLIDE 10: STAGE 3 COGNITIVE DUAL-TASK & GAITNDD ----------------
    s10 = prs.slides.add_slide(blank)
    add_bg(s10); add_transition(s10, "push")
    add_header(s10, "09 · Benchmark 4 — Cognitive Dual-Task & Multi-Disease", "Cognitive-Motor Interference (MCI/AD Marker) & 95.6% GaitNDD AUROC",
               "Testing executive attention load during walking (Serial-7 subtraction) and multi-disease neurodegenerative screening.", 10)
    s10.shapes.add_picture(str(PPT_ASSETS / "fig3_dualtask_ndd.png"), Inches(0.55), Inches(1.58), width=Inches(12.22))
    add_kpi(s10, 0.55, 6.02, 3.90, 0.98, "+47.7% CV", "Stride Variability Surge Under Mental Load (vs +11.1% Ctrl)", "", C_VIOLET)
    add_kpi(s10, 4.70, 6.02, 3.90, 0.98, "88.9% Acc", "Dual-Task Cognitive-Motor Screening (AUROC 0.857)", "", C_CYAN)
    add_kpi(s10, 8.85, 6.02, 3.92, 0.98, "95.61% AUROC", "GaitNDD Screening (PD 93.3%, Huntington's 94.7%, ALS 76.9%)", "", C_MINT)
    set_notes(s10, "Explain clearly how NeuroGait addresses the Alzheimer's/cognitive side scientifically: under Serial-7 mental load, neurological subjects experience a +47.7% explosion in stride variability vs +11.1% in healthy controls. And on GaitNDD, our ensemble achieves 95.61% AUROC across PD, Huntington's cognitive-motor disease, and ALS.")

    # ---------------- SLIDE 11: PERSONAL BASELINE DRIFT & ANIMATED TIMELINE ----------------
    s11 = prs.slides.add_slide(blank)
    add_bg(s11); add_transition(s11, "fade")
    add_header(s11, "10 · Longitudinal Early-Warning Logic (Animated)", "Self-Referenced Baseline Calibration & Multi-Week Alert Persistence",
               "Instead of comparing an elderly user to a 25-year-old athlete, NeuroGait measures persistent deviation from THEIR OWN baseline.", 11)
    s11.shapes.add_picture(str(PPT_ASSETS / "anim_baseline_tracker.gif"), Inches(0.55), Inches(1.68), width=Inches(7.35))
    add_card(s11, 8.12, 1.68, 4.65, 1.62, "Step A · 5-Walk Personal Baseline", [
        "Stores personal median & Median Absolute Deviation (MAD) across cadence, stride CV, step CV, asymmetry & PCI.",
    ], C_MINT, body_size=11.0)
    add_card(s11, 8.12, 3.44, 4.65, 1.65, "Step B · One-Sided Robust Z-Drift", [
        "Tracks worsening directional shifts so a faster cadence never masks rising gait asymmetry or irregularity.",
    ], C_CYAN, body_size=11.0)
    add_card(s11, 8.12, 5.23, 4.65, 1.68, "Step C · Persistence-Gated Triage", [
        "Stage 0 (<1.5σ): Stable Green.\n• Stage 1 (≥1.5σ in 2/4 walks): Watch Amber.\n• Stage 2 (≥2.0σ in 3/5 walks): Doctor Check-up Alert + CSV Export.",
    ], C_CORAL, body_size=10.8)
    set_notes(s11, "Point to the animated 16-week chart: notice how one noisy walk in week 8 does NOT trigger a panic alarm. Only when mild-stage drift persists across 3 of 5 weekly walks does the red Check-up Advised alert fire.")

    # ---------------- SLIDE 12: LIVE APPLICATION & APPLE WATCH SHOWCASE ----------------
    s12 = prs.slides.add_slide(blank)
    add_bg(s12); add_transition(s12, "push")
    add_header(s12, "11 · Live Product Implementation", "Installable Mobile PWA + Apple Watch / WearOS Companion UI",
               "Complete working web & mobile application with live phone IMU capture, real-walk replay, dual-task test, and doctor export.", 12)
    s12.shapes.add_picture(str(app_preview), Inches(0.55), Inches(1.62), width=Inches(8.55))
    add_card(s12, 9.30, 1.62, 3.48, 2.55, "App Capabilities Live Now", [
        "30s Live Phone IMU Walk Recorder (DeviceMotion API).",
        "1-Click Real UCI Smartphone Walk Replay & CSV Upload.",
        "Interactive Serial-7 Dual-Task Cognitive Walk Test.",
        "Smartwatch Wrist Complication Ring.",
    ], C_MINT, body_size=11.0)
    add_card(s12, 9.30, 4.35, 3.48, 2.52, "Deployment Targets", [
        "Android Play Store via Trusted Web Activity (TWA) + manifest.webmanifest.",
        "iOS Home Screen PWA + WatchKit / HealthKit companion bridge.",
        "15.6 KiB Biomarker ONNX + 863 KiB SE-ResBiGRU ONNX.",
    ], C_CYAN, body_size=11.0)
    set_notes(s12, "Transition to or reference the live demo at localhost:8000/warning.html: we can test cohort profiles, replay a real 22-second UCI smartphone walk, load a 16-week longitudinal progression, and export a clinical CSV.")

    # ---------------- SLIDE 13: SCIENTIFIC LIMITATIONS & CLINICAL ROADMAP ----------------
    s13 = prs.slides.add_slide(blank)
    add_bg(s13); add_transition(s13, "fade")
    add_header(s13, "12 · Scientific Integrity & Future Roadmap", "Measured Boundaries Today · Clinical Validation Path Tomorrow",
               "Reporting exact domain boundaries ensures medical trustworthiness and regulatory readiness.", 13)
    add_card(s13, 0.55, 1.68, 5.95, 5.15, "Honest Boundaries Reported in App", [
        "Post-Diagnosis Training Cohorts: Public datasets (Daphnet, GaitPDB, GaitNDD) record already-diagnosed patients vs controls; prospective pre-diagnosis conversion requires longitudinal follow-up.",
        "Cognitive-Motor Proxy vs Alzheimer's Diagnosis: Serial-7 dual-task cost measures executive-motor interference (linked to MCI risk), not CSF/PET amyloid pathology.",
        "Sensor Domain Alignment: Our browser risk engine uses ONLY the 6 dimensionless timing/symmetry biomarkers measurable on a single phone/watch IMU, filling stance/force fields with healthy medians.",
        "Screening Aid, Never a Standalone Diagnosis: Designed strictly to prompt a professional neurology / memory-clinic check-up.",
    ], C_AMBER, body_size=11.5)
    add_card(s13, 6.82, 1.68, 5.95, 5.15, "Phase-2 Clinical & Engineering Roadmap", [
        "1. Native WatchOS (CMMotionManager) & WearOS Health Services background passive bout collector.",
        "2. Prospective 24-Month Cohort Study with neurology clinic partners (PPMI / UK Biobank accelerometry transfer learning).",
        "3. Multi-Modal Digital Biomarkers: Fuse wrist resting-tremor (4–6 Hz), nocturnal sleep actigraphy, speech phonation, and finger-tapping kinematics.",
        "4. Clinician Portal:HL7 FHIR summary export for neurologists showing 6-month stride variability & asymmetry percentiles.",
    ], C_MINT, body_size=11.5)
    set_notes(s13, "Examiners love scientific honesty: clearly distinguish what public datasets prove today vs how our self-referenced longitudinal architecture bridges to prospective clinical validation.")

    # ---------------- SLIDE 14: CONCLUSION & Q&A ----------------
    s14 = prs.slides.add_slide(blank)
    add_bg(s14); add_transition(s14, "push")
    s14.shapes.add_picture(str(ASSETS / "neurogait_hero.jpg"), Inches(7.15), Inches(1.25), width=Inches(5.65))
    add_text(s14, 0.58, 0.55, 6.5, 0.35, "13 · SUMMARY & LIVE DEMONSTRATION", size=11, color=C_MINT, bold=True)
    add_text(s14, 0.58, 0.98, 6.4, 1.15, "Turning Everyday Steps Into\nEarly Neurological Care.", size=32, color=C_INK, bold=True)

    add_card(s14, 0.58, 2.35, 6.25, 3.55, "Key Project Achievements", [
        "Fixed & upgraded MotionLab into the full installable NeuroGait Early-Warning PWA + Smartwatch UI.",
        "Stage 0 Activity Gatekeeper: 95.55% accuracy + orientation-resilient SE-ResBiGRU-Attn ONNX (+23.1 pp noise F1).",
        "Stage 1 Freeze Warning: 52/211 episodes warned 1.12s ahead (3.7× Logistic, 2.6× Transformer).",
        "Stage 2 & 3 Neuro Screening: 0.890 AUROC on Parkinson's GaitPDB (+11.7 pp OOP), 88.9% Dual-Task Cognitive Screening, and 95.61% AUROC on Multi-Disease GaitNDD.",
    ], C_MINT, body_size=11.5)

    add_text(s14, 0.58, 6.18, 6.4, 0.85, "Thank You!  ·  Questions & Live Demo\nSouvik Ghosh  |  github.com/souvikDevloper/motionlab-har", size=14, color=C_CYAN, bold=True)
    set_notes(s14, "Conclude with the four headline metrics and invite the panel for questions and the live browser/mobile demonstration.")

    out_repo = REPO / "NeuroGait_Early_Warning_Final_Presentation.pptx"
    out_dl = Path(r"c:\Users\SOUVIK\Downloads\NeuroGait_Early_Warning_Final_Presentation.pptx")
    prs.save(str(out_repo))
    shutil.copy2(out_repo, out_dl)
    print(f"Saved 14-slide animated presentation to:\n  1) {out_repo}\n  2) {out_dl}")


if __name__ == "__main__":
    build_deck()
