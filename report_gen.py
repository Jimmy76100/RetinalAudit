"""Two fixed A4 pages; plain-English charts, fundus panels and PDF stay in memory."""
import base64
import io
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
from fpdf import FPDF
from PIL import Image

NAVY = (19, 36, 59)
BODY = (38, 48, 60)
MUTED = (82, 103, 122)
APTOS = [.98, .66, .82, .57, .65, .93, .75]
IDRID = [.79, .14, .72, .58, .64, .92, .80]
BIO_LABELS = [
    ("Overall eye brightness", "Brightness inside retinal area"),
    ("Light-to-dark contrast", "Contrast across retinal tissue"),
    ("Bright vs. dark balance", "Balance of bright vs. dark spots"),
    ("Bright yellow spots", "Bright patches (possible exudates)"),
    ("Peak bright highlights", "Strongest bright highlights"),
    ("Red-to-green color tone", "Natural retinal color balance"),
    ("Dark spot fraction", "Dark pixels (possible tiny bleeds)"),
    ("Blood vessel sharpness", "Clarity of vessel edges & focus"),
]


def plain(value):
    text = str(value).translate(
        str.maketrans({
            "→": "->", "–": "-", "—": "-", "≥": ">=", "≤": "<=", "α": "alpha",
            "·": " / ", "’": "'", "‘": "'", "“": '"', "”": '"', "✓": "OK",
        })
    )
    return unicodedata.normalize("NFKD", text).encode("ascii", "replace").decode()


def z_label(z):
    if z >= 1.5:
        return f"High ({z:+.2f})"
    if z >= 0.75:
        return f"Sl. High ({z:+.2f})"
    if z <= -1.5:
        return f"Low ({z:+.2f})"
    if z <= -0.75:
        return f"Sl. Low ({z:+.2f})"
    return f"Typical ({z:+.2f})"


def encode(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    buf.seek(0)
    return buf


def charts(s):
    fig = Figure(figsize=(8.4, 2.6), layout="constrained")
    left, right = fig.subplots(1, 2)

    bars_l = left.bar(
        range(5),
        [p * 100 for p in s["probs"]],
        color=["#152a40" if i == s["grade"] else "#aabcca" for i in range(5)],
    )
    left.bar_label(bars_l, fmt="%.0f%%", fontsize=7.5, padding=2)
    left.set(
        xticks=range(5),
        xticklabels=["No DR", "Mild", "Moderate", "Severe", "PDR"],
        ylabel="Likelihood (%)",
        title="Likelihood of each DR stage",
    )
    left.set_ylim(0, 114)

    x = np.arange(2)
    if s["mode"] == "full":
        b1 = right.bar(x - .17, [v * 100 for v in s["base"][2:]], .32, label="General models", color="#9eafbf")
        b2 = right.bar(x + .17, [v * 100 for v in s["final"][2:]], .32, label="After specialists", color="#152a40")
        right.bar_label(b1, fmt="%.0f%%", fontsize=7, padding=2)
        right.bar_label(b2, fmt="%.0f%%", fontsize=7, padding=2)
    else:
        b2 = right.bar(x, [v * 100 for v in s["final"][2:]], .35, label="Active model(s)", color="#152a40")
        right.bar_label(b2, fmt="%.0f%%", fontsize=7.5, padding=2)

    right.hlines([g * 100 for g in s["gates"][2:]], x - .38, x + .38, color="#b5532a", linestyle="--", linewidth=1.6, label="Alert cutoff")
    right.set(
        xticks=x,
        xticklabels=["Severe or worse\n(Grade 3+)", "Proliferative\n(Grade 4)"],
        ylabel="Risk score (%)",
        title="Specialist check: advanced stages" if s["mode"] == "full" else "Active cutoffs (no specialists)",
    )
    right.set_ylim(0, 114)
    right.legend(fontsize=7, loc="upper right", frameon=False)

    for ax in (left, right):
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    a = encode(fig)

    fig = Figure(figsize=(8.4, 2.55), layout="constrained")
    ax = fig.subplots()
    x = np.arange(7)
    for offset, values, label, color in [
        (-.18, APTOS, "APTOS main validation (N=733)", "#152a40"),
        (.18, IDRID, "IDRiD unseen hospital camera (N=103)", "#a2b6c3"),
    ]:
        bars = ax.bar(x + offset, values, .36, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set(
        ylim=(0, 1.25),
        ylabel="Accuracy (F1)",
        xticks=x,
        xticklabels=["No DR", "Mild*", "Moderate", "Severe", "PDR", "Referable (2+)", "Urgent (3-4)"],
    )
    ax.legend(ncol=2, fontsize=8, loc="upper center", frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return a, encode(fig)


def _wrap_line(p, text, max_w):
    words = text.split()
    if not words:
        return []
    out, cur = [], words[0]
    for w in words[1:]:
        cand = cur + " " + w
        if p.get_string_width(cand) <= max_w:
            cur = cand
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def _draw_explanation(p, text, start_y=182, max_y=277):
    clean_text = plain(text).strip()
    raw_lines = [ln.strip() for ln in clean_text.splitlines()]

    chosen = (7.8, 3.8)
    for fsize, lh in [(9.4, 4.45), (8.9, 4.25), (8.4, 4.0), (7.8, 3.8)]:
        sim_y = start_y
        for ln in raw_lines:
            if not ln:
                sim_y += 1.6
                continue
            is_head = bool(re.match(r"^[1-3]\.\s+", ln))
            p.set_font("Helvetica", "B" if is_head else "", fsize + (0.3 if is_head else 0))
            wrapped = _wrap_line(p, ln, 184)
            sim_y += len(wrapped) * lh + (0.8 if is_head else 0.4)
        if sim_y <= max_y:
            chosen = (fsize, lh)
            break

    fsize, lh = chosen
    y = start_y
    for ln in raw_lines:
        if y > max_y - lh:
            break
        if not ln:
            y += 1.5
            continue
        is_head = bool(re.match(r"^[1-3]\.\s+", ln))
        p.set_font("Helvetica", "B" if is_head else "", fsize + (0.3 if is_head else 0))
        p.set_text_color(*(NAVY if is_head else BODY))
        wrapped = _wrap_line(p, ln, 184)
        for idx, wline in enumerate(wrapped):
            if y > max_y - lh:
                break
            if y + lh > max_y - lh and idx < len(wrapped) - 1:
                wline = wline[:-3].rstrip() + "..."
            p.set_xy(12, y)
            p.cell(186, lh, wline)
            y += lh
        y += 0.8 if is_head else 0.4


def build_report(s, explanation):
    p = FPDF()
    p.set_auto_page_break(False)
    p.set_title("Multimodal AI Diabetic Retinopathy Screening & Audit Report")

    def label(x, y, value, size=10, bold=False, color=NAVY):
        p.set_font("Helvetica", "B" if bold else "", size)
        p.set_text_color(*color)
        p.text(x, y, plain(value))

    def header(title, page):
        p.add_page()
        p.set_fill_color(*NAVY)
        p.rect(0, 0, 210, 29, "F")
        label(12, 10, "PDEU   /   RETINAL SCREENING LAB", 8, True, (193, 215, 227))
        label(12, 21, title, 15, True, (255, 255, 255))
        label(12, 289, "PDEU  /  Computer Science and Engineering", 8)
        label(181, 289, f"{page}  /  2", 8)

    header("Multimodal AI Diabetic Retinopathy Screening & Audit Report", 1)
    label(12, 40, f"Scan {s['scan_id']}    |    {s['timestamp']}", 10, True)
    label(12, 48, f"{s['mode_label']}    |    {s['hardware']}    |    {s['views']}-view    |    {s['seconds']:.2f} s    |    {len(s['models'])} models", 9)

    p.set_fill_color(232, 240, 243)
    p.rect(12, 54, 186, 36, "F")
    label(16, 64.5, f"Grade {s['grade']}   /   {s['stage']}", 15.5, True)
    p.set_font("Helvetica", "", 8.8)
    p.set_text_color(*BODY)
    g_lines = _wrap_line(p, plain(f"Clinical guidance: {s['triage']}"), 178)[:2]
    for gi, gln in enumerate(g_lines):
        p.text(16, 71.5 + gi * 4.4, gln)
    label(16, 86, f"Estimated likelihood for this grade: {s['confidence']:.1%}", 8.8, color=MUTED)

    panels = [
        ("Original Eye Photo", "Cropped fundus image"),
        ("Enhanced Contrast (Ben Graham)", "Highlights spots & bleeds"),
        ("AI Focus Map (Grad-CAM)", "Red/yellow = AI attention"),
    ]
    for i, ((title, sub), img) in enumerate(zip(panels, s["images"])):
        x = 12 + i * 63
        with Image.open(io.BytesIO(base64.b64decode(img))) as panel:
            panel.thumbnail((600, 600), Image.Resampling.LANCZOS)
            p.image(panel, x=x, y=95, w=60, h=60, keep_aspect_ratio=True)
        label(x, 160.5, title, 8.5, True)
        label(x, 165, sub, 7.5, False, MUTED)

    label(12, 177, "Plain-English Summary: What Happened & Why", 13.5, True)
    _draw_explanation(p, explanation, start_y=182, max_y=277 if s["scaled"] else 268)

    if not s["scaled"]:
        label(12, 274, "Scaler unavailable: normal-range eye measurement comparisons were skipped.", 9, True)

    header("Screening evidence & reliability audit", 2)
    a, b = charts(s)
    label(12, 37, "Live scan probabilities & specialist check", 11.5, True)
    p.image(a, x=12, y=39.5, w=186)

    label(12, 104, "Eye image measurements (Retinal biomarkers)", 11.5, True)
    positions = [13, 68, 92, 128]
    for x, title in zip(positions, ["Measurement", "Value", "vs. Normal (z)", "What it means"]):
        label(x, 111.5, title, 8.8, True)
    for i, row in enumerate(s["bio"]):
        y = 118.5 + i * 5.6
        nice_name, short_desc = BIO_LABELS[i]
        comp = z_label(row["z"]) if s["scaled"] else "N/A"
        for x, value in zip(positions, [nice_name, f"{row['raw']:.4g}", comp, short_desc]):
            label(x, y, value, 8.3, color=BODY)

    label(12, 170, "System accuracy by stage & referral group (F1: 0 to 1, higher is better)", 11.5, True)
    p.image(b, x=12, y=172.5, w=186)
    label(12, 234.5, "* IDRiD Mild test set had only 5 eyes (100% graded within 1 stage). Referable = Grade 2+; Urgent = Grade 3-4.", 7.8, color=MUTED)

    p.set_fill_color(232, 240, 243)
    p.rect(12, 239.5, 186, 19.5, "F")
    label(15, 246.5, "Reliability & hospital-camera audit", 9, True)
    label(15, 252.5, "5-fold validation agreement (QWK): 0.9048  |  Unseen Kowa camera: 78.6% confident when right vs 63.5% when wrong.", 7.8, color=BODY)
    label(15, 257.2, "Cross-camera fine-tuning improved exact grade matches from 59 -> 69 out of 103 eyes (+10 eyes).", 7.8, color=BODY)

    label(12, 266.5, "Clinical decision-support aid only. All AI findings require direct clinical verification alongside full eye examination.", 8.3)
    label(12, 274, "Jaimeet Nirmal Patel (23BCP027)  /  Harshil Parmar (23BCP496D)", 9, True)
    label(12, 280, "Mentor: Dr. Siddheshwar Routrey, Assistant Professor  /  PDEU, Gandhinagar  /  November 2026", 8, color=MUTED)
    return bytes(p.output())
