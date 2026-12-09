"""ACM SIG two-column paper (12-page target) aligned with the IEEE
manuscript and the thesis facts that paper left out.

Captions sit under every table and figure (Times New Roman, 9 pt, bold,
centered). Wide floats use a continuous one-column section and the text
then returns to two columns. Numbers are taken from the thesis and from
main-4.pdf; nothing here is recomputed.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Twips
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_acm import page_setup, set_run_font, style_paragraph

SERIF = "Times New Roman"
ASSET = Path(r"C:\Users\PC\Documents\4CSE\Thesis 2\VERITAS\manuscript\_acm_work\assets")
OUT = Path(r"C:\Users\PC\Documents\4CSE\Thesis 2\VERITAS\manuscript\VERITAS_ACM_FullPaper_12pp.docx")
PDF_OUT = Path(r"C:\Users\PC\Documents\4CSE\Thesis 2\VERITAS\manuscript\VERITAS_ACM_FullPaper_12pp.pdf")

_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")


def xp(exp: int) -> str:
    return "10" + str(exp).translate(_SUP)


def sci(mantissa: str, exp: int) -> str:
    return f"{mantissa}×{xp(exp)}"


P_MC = sci("2.111", -34)
P_RGB = sci("5.763", -3)
P_MS = sci("9.43", -33)
P_SEG = sci("1.45", -31)
P_DICE = sci("6.07", -212)
P_IOU = sci("2.57", -213)
P_CH_RGB = sci("2.994", -7)


def shade_none(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)


def set_cell_edges(cell, edges):
    """edges: dict edge -> (sz, val). Missing edges are nil."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcB = tcPr.find(qn("w:tcBorders"))
    if tcB is None:
        tcB = OxmlElement("w:tcBorders")
        tcPr.append(tcB)
    for edge in ("top", "left", "bottom", "right"):
        el = tcB.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcB.append(el)
        if edge in edges:
            sz, val = edges[edge]
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
            el.set(qn("w:sz"), "0")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "auto")


def cell_margins(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = tcPr.find(qn("w:tcMar"))
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tcPr.append(mar)
    for m, w in (("top", "36"), ("left", "50"), ("bottom", "36"), ("right", "50")):
        node = mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            mar.append(node)
        node.set(qn("w:w"), w)
        node.set(qn("w:type"), "dxa")


def set_tc_w(cell, inches):
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(int(round(inches * 1440))))
    tcW.set(qn("w:type"), "dxa")
    v = tcPr.find(qn("w:vAlign"))
    if v is None:
        v = OxmlElement("w:vAlign")
        tcPr.append(v)
    v.set(qn("w:val"), "center")


def cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trPr.append(el)


def set_tbl_w(table, inches):
    tbl = table._tbl
    tblPr = tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(int(round(inches * 1440))))
    tblW.set(qn("w:type"), "dxa")
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    jc = tblPr.find(qn("w:jc"))
    if jc is None:
        jc = OxmlElement("w:jc")
        tblPr.append(jc)
    jc.set(qn("w:val"), "center")
    ind = tblPr.find(qn("w:tblInd"))
    if ind is None:
        ind = OxmlElement("w:tblInd")
        tblPr.append(ind)
    ind.set(qn("w:w"), "0")
    ind.set(qn("w:type"), "dxa")
    for child in list(tblPr):
        if child.tag == qn("w:tblpPr"):
            tblPr.remove(child)
    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        tbl.remove(grid)


def set_grid(table, widths):
    tbl = table._tbl
    grid = OxmlElement("w:tblGrid")
    for w in widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w * 1440))))
        grid.append(gc)
    tbl.tblPr.addnext(grid)


def fill_cell(cell, text, *, bold=False, width=None, align="center", edges=None, size=8):
    cell.text = ""
    p = cell.paragraphs[0]
    al = WD_ALIGN_PARAGRAPH.LEFT if align == "left" else WD_ALIGN_PARAGRAPH.CENTER
    style_paragraph(p, align=al, before=0, after=0, first=0, line=1.0, keep_next=False)
    run = p.add_run(text)
    set_run_font(run, SERIF, size, bold=bold)
    shade_none(cell)
    cell_margins(cell)
    if width:
        set_tc_w(cell, width)
    if edges:
        set_cell_edges(cell, edges)


def edges_for(row_idx, n_rows):
    if row_idx == 0:
        return {"top": (12, "single"), "bottom": (6, "single")}
    if row_idx == n_rows - 1:
        return {"bottom": (12, "single")}
    return {}


def keep_last_row_with_caption(row):
    for cell in row.cells:
        for p in cell.paragraphs:
            p.paragraph_format.keep_with_next = True


def begin_wide(doc):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    page_setup(sec, 1)


def end_wide(doc):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    page_setup(sec, 2)


def spacer(doc, before=8, after=1):
    p = doc.add_paragraph()
    style_paragraph(
        p,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        before=before,
        after=after,
        first=0,
        line=1.0,
        keep_next=True,
    )
    pPr = p._p.get_or_add_pPr()
    spacing = pPr.find(qn("w:spacing"))
    if spacing is not None:
        spacing.set(qn("w:line"), "20")
        spacing.set(qn("w:lineRule"), "exact")
    set_run_font(p.add_run(" "), SERIF, 1)
    return p


def add_caption(doc, text):
    cap = doc.add_paragraph()
    style_paragraph(
        cap,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        before=2,
        after=8,
        first=0,
        line=1.0,
        keep_together=True,
    )
    set_run_font(cap.add_run(text), SERIF, 9, bold=True)
    return cap


def add_table(doc, headers, rows, widths, caption, aligns=None, full=True, size=8, keep_together=True):
    if aligns is None:
        aligns = ["center"] * len(headers)
    if sum(widths) > 6.95:
        raise ValueError(f"table wider than the text block: {sum(widths):.2f} in ({caption[:40]})")
    if full:
        begin_wide(doc)
    spacer(doc, before=8, after=1)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.autofit = False
    table.allow_autofit = False
    total = sum(widths)
    set_tbl_w(table, total)
    set_grid(table, widths)
    n = 1 + len(rows)
    cant_split(table.rows[0])
    set_repeat_header(table.rows[0])
    for j, h in enumerate(headers):
        fill_cell(
            table.rows[0].cells[j],
            h,
            bold=True,
            width=widths[j],
            align="center",
            edges=edges_for(0, n),
            size=size,
        )
    for i, row in enumerate(rows):
        cant_split(table.rows[i + 1])
        for j, val in enumerate(row):
            fill_cell(
                table.rows[i + 1].cells[j],
                val,
                bold=(j == 0),
                width=widths[j],
                align=aligns[j],
                edges=edges_for(i + 1, n),
                size=size,
            )
    if keep_together:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    else:
        keep_last_row_with_caption(table.rows[-1])
    add_caption(doc, caption)
    if full:
        end_wide(doc)
    return table


def picture_size(path, width_in, max_h):
    im = Image.open(path)
    w, h = im.size
    height = width_in * h / w
    if max_h and height > max_h:
        height = max_h
        width_in = height * w / h
    return width_in, height


def add_figure(doc, path, caption, width, max_h=None):
    begin_wide(doc)
    w, h = picture_size(path, width, max_h)
    holder = doc.add_paragraph()
    style_paragraph(
        holder,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        before=10,
        after=2,
        first=0,
        line=1.0,
        keep_next=True,
        keep_together=True,
    )
    run = holder.add_run()
    run.add_picture(str(path), width=Inches(w), height=Inches(h))
    add_caption(doc, caption)
    end_wide(doc)


def add_p(doc, text, indent=True, size=10, after=2, before=0):
    p = doc.add_paragraph()
    style_paragraph(
        p,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        before=before,
        after=after,
        first=10 if indent else 0,
        line=1.0,
    )
    set_run_font(p.add_run(text), SERIF, size)
    return p


def add_h(doc, text, level):
    p = doc.add_paragraph()
    if level == 1:
        style_paragraph(
            p,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            before=9,
            after=3,
            first=0,
            line=1.0,
            keep_next=True,
        )
        set_run_font(p.add_run(text), SERIF, 11, bold=True)
    else:
        style_paragraph(
            p,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            before=7,
            after=2,
            first=0,
            line=1.0,
            keep_next=True,
        )
        set_run_font(p.add_run(text), SERIF, 10, bold=True, italic=True)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph()
    style_paragraph(
        p,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        before=0,
        after=1,
        left=0,
        hanging=12,
        line=1.0,
    )
    set_run_font(p.add_run("• " + text), SERIF, 10)
    return p


def add_eq(doc, text):
    p = doc.add_paragraph()
    style_paragraph(
        p,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        before=2,
        after=2,
        first=0,
        line=1.0,
    )
    set_run_font(p.add_run(text), SERIF, 10, italic=True)
    return p


def add_step(doc, text):
    p = doc.add_paragraph()
    style_paragraph(
        p,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        before=0,
        after=1,
        left=0,
        hanging=14,
        line=1.0,
    )
    set_run_font(p.add_run(text), SERIF, 9)
    return p


def new_doc():
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = SERIF
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), SERIF)
    sec = doc.sections[0]
    page_setup(sec, 1)
    return doc


def add_front(doc):
    title = doc.add_paragraph()
    style_paragraph(title, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=6, first=0, line=1.0)
    set_run_font(
        title.add_run(
            "VERITAS: A Vision-based EfficientNet-Reinforced Image Tampering "
            "Authentication and ASPP-Segmentation MTL-Framework"
        ),
        SERIF,
        16,
        bold=True,
    )
    authors = doc.add_paragraph()
    style_paragraph(authors, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=0, first=0, line=1.0)
    set_run_font(
        authors.add_run(
            "Shanley Clarence R. Lacanlale, Mikyla Paula R. Caras, "
            "Nathaniel Joseph A. Escuro, Andrea Helaena L. Estrella"
        ),
        SERIF,
        11,
    )
    aff = doc.add_paragraph()
    style_paragraph(aff, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=0, first=0, line=1.0)
    set_run_font(
        aff.add_run(
            "College of Information and Computing Sciences, University of Santo Tomas, Manila, Philippines"
        ),
        SERIF,
        10,
        italic=True,
    )
    mail = doc.add_paragraph()
    style_paragraph(mail, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=6, first=0, line=1.0)
    set_run_font(
        mail.add_run(
            "clarenceshanley@gmail.com, carasmikyla02@gmail.com, "
            "escuro.nathaniel@gmail.com, andreahelaena@gmail.com"
        ),
        SERIF,
        9,
    )
    ab = doc.add_paragraph()
    style_paragraph(ab, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=2, after=2, first=0, line=1.0)
    set_run_font(ab.add_run("Abstract—"), SERIF, 10, bold=True, italic=True)
    set_run_font(
        ab.add_run(
            "Most face-forgery detectors return a single real-or-fake score and give an "
            "investigator no indication of which pixels were altered. We present VERITAS, "
            "a multi-task model that labels a face crop as authentic or manipulated and "
            "outputs a pixel mask of the edited region. An ImageNet-pretrained EfficientNet-B7 "
            "encoder feeds a DeepLabV3+ decoder built around atrous spatial pyramid pooling "
            "(ASPP) at dilation rates 3, 6, and 12. A separate color Spatial Rich Model (SRM) "
            "noise-residual branch votes alongside the RGB branch. A bounded learned gate mixes "
            "the two logits, and a residual term whose scale is at most 0.25 is added to that "
            "mix. We compare VERITAS with three reference models on the official OpenForensics "
            "splits. On the standard test set of 10,905 faces, VERITAS reaches 89.56% accuracy, "
            f"F1 0.903, and 0.9733 ROC-AUC, against 86.69% for an EfficientNet-B7 classifier "
            f"(McNemar p = {P_MC}). The SRM expert alone reaches 89.59% accuracy (AUC 0.9626); "
            "fusion does not differ significantly from that expert (p = 0.755). Median Dice "
            "against generated masks is 0.9763, slightly below a segmentation-only model "
            "(0.9780) but with a higher mean (0.9464). On a 5,000-face Test-Challenge sample, "
            "accuracy falls to 78.30%, and the 0.38 percentage-point margin over the baseline "
            "is not significant (p = 0.447). All evaluation stays within the OpenForensics family."
        ),
        SERIF,
        10,
    )
    ix = doc.add_paragraph()
    style_paragraph(ix, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=2, after=2, first=0, line=1.0)
    set_run_font(ix.add_run("Index Terms—"), SERIF, 10, bold=True, italic=True)
    set_run_font(
        ix.add_run(
            "deepfake detection, face manipulation, forgery localization, multi-task learning, "
            "EfficientNet, DeepLabV3+, SRM noise residuals"
        ),
        SERIF,
        10,
        italic=True,
    )
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    page_setup(sec2, 2)


def add_intro(doc):
    add_h(doc, "I. INTRODUCTION", 1)
    add_p(
        doc,
        "Generative models can now produce face edits that keep consistent lighting, "
        "symmetry, and skin texture [1], [2]. Surveys of the field describe a shift from "
        "hand-crafted edits such as splicing and copy-move toward learned face synthesis, "
        "and treat reliable detection as an open problem [3]–[5].",
        indent=False,
    )
    add_p(
        doc,
        "Current detectors have two limits that matter here. The first is generalization: "
        "detectors that score well on the dataset they were trained on often degrade on "
        "data from other sources [6]. The second is evidence. A binary classifier states "
        "a verdict but cannot show which pixels were altered, and a score without that "
        "spatial record is hard to defend when the result will be used as evidence [7], [8]. "
        "A pixel mask gives a reviewer a region to check against the image.",
    )
    add_p(
        doc,
        "This paper addresses the evidence problem and reports what our data can and "
        "cannot say about generalization. VERITAS shares one EfficientNet-B7 encoder [9] "
        "between a classification head and a DeepLabV3+ segmentation head [10], and it "
        "adds a color SRM branch whose vote is mixed with the RGB vote by a learned gate "
        "plus a bounded residual. We train and test on OpenForensics [11], a large "
        "in-the-wild benchmark with face-level forgery masks. The frequency (FFT) stream "
        "used in an ablation is not part of the final model.",
    )
    add_p(doc, "Our contributions are:", indent=False)
    add_bullet(
        doc,
        "A multi-task detector that returns both a manipulation probability and a 600×600 "
        "mask, with an SRM forensic expert whose pooling is guided by the predicted mask, "
        "and a fusion rule that adds a residual term bounded by 0.25 to the gated mix (Section III).",
    )
    add_bullet(
        doc,
        "A four-model ablation on the official OpenForensics test split with paired "
        "significance tests for classification (McNemar) and localization (Wilcoxon), "
        "including the comparison of the fused output with each expert (Sections IV-A to IV-C).",
    )
    add_bullet(
        doc,
        "The gate analysis that led us to drop the FFT stream (weight 0.007), plus "
        "Test-Challenge, degradation, and latency results, with the training recipe "
        "recorded beside the reference models (Sections IV-D to IV-F and the Appendix).",
    )


def add_related(doc):
    add_h(doc, "II. RELATED WORK", 1)
    add_p(
        doc,
        "CNN classifiers for forgery detection. Many face-forgery detectors start from "
        "ImageNet-pretrained backbones such as VGG [12], ResNet [13], Inception [14], and "
        "EfficientNet [9]. EfficientNet grows network depth, channel width, and input size "
        "in fixed proportion, and its B7 variant is sized for 600×600 inputs. Eilia et al. [15] "
        "fine-tuned VGG-16, ResNet-50, InceptionV3, and several EfficientNet variants on "
        "OpenForensics. Gao et al. [16] strengthened high-frequency cues to detect deepfakes "
        "in heavily compressed content. These models output a label only.",
        indent=False,
    )
    add_p(
        doc,
        "Localization and multi-task learning. Nguyen et al. [17] trained one network with "
        "a shared encoder and a Y-shaped decoder to classify manipulated faces and segment "
        "the altered regions, reporting that the tasks help each other. Hao et al. [18] "
        "combined RGB and noise-domain branches with edge supervision for splicing "
        "localization. Segmentation has also been used to support classification: Tanfoni "
        "et al. [19] retrained a DeepLabV3+ face-segmentation model as a StyleGAN2 face "
        "detector, and Nair et al. [20] found that segmenting skin lesions with DeepLabV3+ "
        "before classifying them raised accuracy.",
    )
    add_p(
        doc,
        "Where VERITAS differs. VERITAS returns a mask as well as a label. Relative to "
        "earlier multi-task forensic models, it uses a high-resolution EfficientNet-B7 "
        "encoder with an ASPP decoder, keeps the noise-residual branch as a separate expert "
        "instead of stacking it into the input, and uses the predicted mask to guide how "
        "that expert pools its features. OpenForensics [11] supplies face-level masks for "
        "the in-the-wild images used to train and test the model.",
    )


def add_method(doc):
    add_h(doc, "III. METHOD", 1)
    add_h(doc, "A. Data", 2)
    add_p(
        doc,
        "We use the official OpenForensics splits as distributed on Kaggle: 140,002 training, "
        "39,428 validation, and 10,905 test faces (5,413 real and 5,492 fake in the test "
        "split). Each image has a single stored face box and a single generated binary mask. "
        "No samples are dropped to balance classes. Mask quality was reviewed on the training "
        "and validation splits only, and no test image was kept or removed on that basis. "
        "Real faces receive an all-zero mask target.",
        indent=False,
    )
    add_p(
        doc,
        "Each face crop is letterboxed to 600×600, preserving aspect ratio, and normalized "
        "with ImageNet statistics. A valid-canvas mask marks the padded border so that "
        "padding is ignored by the segmentation loss and the mask metrics. Fake images "
        "whose generated mask is empty still count toward classification but skip the "
        "segmentation loss.",
    )
    add_h(doc, "B. Architecture", 2)
    add_p(
        doc,
        "Fig. 1 is the finalized model. The RGB crop enters an ImageNet-pretrained "
        "EfficientNet-B7 unchanged; forensic channels are not stacked into its first "
        "convolution. An earlier diagram in the thesis still draws the local FFT stream. "
        "That stream was evaluated and then removed, so it does not appear here.",
        indent=False,
    )
    add_figure(
        doc,
        ASSET / "fig_ieee_arch.png",
        "Fig. 1. Finalized VERITAS. The RGB crop and its 9-channel color SRM residual are encoded separately. "
        "The segmentation head reads EfficientNet-B7 stages 2, 5, and 7 together with the 38×38 SRM map and uses ASPP dilations 3, 6, and 12. "
        "The SRM expert pools the 19×19 map under the predicted mask. The expert logits are mixed by a learned weight α in [0.35, 0.65]. "
        "A residual term bounded by 0.25, defined in (2), is added to this mix and is not drawn as a separate block. "
        "The FFT stream from the ablation is not part of this model.",
        6.85,
        1.8,
    )
    add_p(
        doc,
        "SRM branch. Three fixed 5×5 Spatial Rich Model (SRM) high-pass kernels [21] are "
        "applied to each color channel, giving a 9-channel noise residual. Each kernel is "
        "divided by the sum of its absolute values. The residual is tanh-bounded and gated "
        "by an eroded valid-canvas mask. A forensic encoder of residual convolution blocks "
        "with GroupNorm, not a second EfficientNet, maps the residual to feature maps at "
        "38×38 (128 channels) and 19×19 (256 channels).",
        indent=False,
    )
    add_p(
        doc,
        "Segmentation head. The decoder follows DeepLabV3+ but uses depthwise-separable "
        "convolutions and GroupNorm, with a 48-channel low-level skip. It takes the 38×38 "
        "SRM map along with features from backbone stages 2, 5, and 7. Its ASPP block has "
        "a 1×1 convolution, three separable 3×3 atrous branches with dilation rates 3, 6, "
        "and 12, and image-level pooling. The output is upsampled to 600×600 and passed "
        "through a sigmoid.",
    )
    add_p(
        doc,
        "Dual-expert classification. The RGB expert pools over valid pixels, applies "
        "dropout of 0.2, and maps the result to a logit z_rgb with a linear layer. It does "
        "not see the mask. The SRM expert pools the 19×19 forensic map under the predicted "
        "mask, using global, foreground, background, and absolute foreground-minus-background "
        "pools, and adds four mask statistics to produce a logit z_srm. With learnable "
        "scalars a and b, the gate and the residual scale are",
    )
    add_eq(doc, f"α = 0.35 + 0.30·σ(a),    s = 0.25·tanh(b)    (1)")
    add_p(
        doc,
        "so α stays in [0.35, 0.65] and s stays in [−0.25, 0.25]. The fused logit is the "
        "gated mix plus that residual,",
        indent=False,
    )
    add_eq(doc, "z = α z_rgb + (1 − α) z_srm + s · tanh(r)    (2)")
    add_p(
        doc,
        "where r is a linear map of the concatenation of z_rgb, z_srm, their absolute "
        "difference, and the mask statistics. A sigmoid turns z into a manipulation "
        "probability. Faces scoring 0.5 or higher are labeled fake, and the mask is "
        "thresholded at 0.5 inside the valid canvas. After training, α = 0.4594 "
        "(Section IV-B).",
        indent=False,
    )
    add_h(doc, "C. Training", 2)
    add_p(
        doc,
        "The loss is the sum of a classification term, auxiliary expert terms, and a "
        "weighted segmentation term,",
        indent=False,
    )
    add_eq(doc, "L = 1.0·BCE(z, y) + 0.50·BCE(z_rgb, y)")
    add_eq(doc, "+ 0.50·BCE(z_srm, y) + λ_seg L_seg    (3)")
    add_p(
        doc,
        "For a fake face with a nonempty mask, L_seg is the mean of pixel-wise BCE and "
        "Dice loss over valid pixels. For a real face it is BCE against the all-zero "
        "target. Fake faces with an empty generated mask are excluded from L_seg. "
        "Letterbox padding is excluded from both terms.",
        indent=False,
    )
    add_p(
        doc,
        "Two searches on OpenForensics-Wild subsets, both separate from the test split, "
        "fixed the main hyperparameters (Tables I and II). On 3,990 images, a new-layer "
        f"learning rate of 1×{xp(-4)} gave the highest accuracy (0.9008). On 4,000 images, "
        "λ_seg = 0.5 gave the highest accuracy (0.8228) and mIoU (0.6284). All three "
        "segmentation weights fell within 0.2 percentage points of each other, and "
        "λ_seg = 0.25 had a slightly higher F1 (0.8344) and Dice (0.6809). Finalized "
        "VERITAS uses λ_seg = 0.50, the value with the best accuracy on that search.",
    )
    add_table(
        doc,
        ["Rate", "Acc.", "F1", "Prec.", "Rec."],
        [
            [f"5×{xp(-5)}", "0.8847", "0.8851", "0.8846", "0.8855"],
            [f"1×{xp(-4)}", "0.9008", "0.8994", "0.9138", "0.8855"],
            [f"2×{xp(-4)}", "0.8827", "0.8777", "0.9195", "0.8395"],
        ],
        [1.30, 1.05, 1.05, 1.05, 1.05],
        "Table I. Learning-rate search on an OpenForensics-Wild subset (n = 3,990), separate from the test split. The selected rate is 1×10⁻⁴.",
        aligns=["center"] * 5,
        full=True,
    )
    add_table(
        doc,
        ["λ_seg", "Acc.", "F1", "Dice", "mIoU"],
        [
            ["0.25", "0.8223", "0.8344", "0.6809", "0.6279"],
            ["0.5", "0.8228", "0.8338", "0.6787", "0.6284"],
            ["1.0", "0.8208", "0.8324", "0.6759", "0.6275"],
        ],
        [1.20, 1.05, 1.05, 1.05, 1.05],
        "Table II. Segmentation-weight search on an OpenForensics-Wild subset (n = 4,000), separate from the test split. λ_seg = 0.5 had the highest accuracy and mIoU.",
        aligns=["center"] * 5,
        full=True,
    )
    add_p(
        doc,
        "VERITAS was then trained on the full training split in two stages: one epoch at "
        f"learning rate 3×{xp(-4)} with the backbone frozen, then two epochs at 1.5×{xp(-4)} "
        f"with the backbone at one tenth of that rate (1.5×{xp(-5)}). Training used AdamW, "
        "mixed precision, frozen BatchNorm statistics, and two Kaggle Tesla T4 GPUs with "
        "distributed data parallelism, for an effective batch of 16 (4 per GPU × 2 GPUs × 2 "
        "accumulation steps). Augmentation covered brightness and contrast, synchronized "
        "horizontal flips, JPEG compression at quality 45 to 95, downscaling, and Gaussian "
        "blur (Table X). The checkpoint was selected using accuracy on a stratified set of "
        "8,000 validation images, and the test split played no part in that choice. Seed "
        "42 was used throughout. Appendix C lists this recipe next to the single-stage "
        "recipe of the reference models.",
        indent=False,
    )
    add_h(doc, "D. Reference models", 2)
    add_p(
        doc,
        "Three reference models isolate the two added components. Baseline EfficientNet-B7 "
        "is RGB classification only. Multi-stream (no segmentation) is RGB with SRM and "
        "local FFT streams fused late, and no mask head. Segmentation (no multi-stream) is "
        "RGB with the separable DeepLabV3+ head. They share one single-stage setup: AdamW [22] "
        f"with learning rates 1×{xp(-4)} (new layers) and 1×{xp(-5)} (backbone), weight decay "
        f"1×{xp(-4)}, batch size 4, three epochs, 5% linear warmup then cosine decay, frozen "
        "BatchNorm statistics, λ_seg = 0.25, flip and brightness/contrast augmentation only, "
        "and seed 42. The checkpoint with the best validation accuracy was kept. VERITAS "
        "therefore differs from these models in its training recipe as well as its "
        "architecture (Section IV-F and Table IX).",
        indent=False,
    )
    add_h(doc, "E. Evaluation", 2)
    add_p(
        doc,
        "Fake is the positive class. We report accuracy, precision, recall, F1, and ROC-AUC "
        "on the 10,905-face test split. Dice and mIoU are computed per image on the 5,492 "
        "fake test faces with a nonempty generated mask. We report medians because most "
        "per-image scores cluster near the top of the range, and we give means alongside. "
        "For real faces we report the share whose predicted mask is not empty. Paired "
        "classification decisions are compared with McNemar’s exact test [23] and paired "
        "per-image Dice and mIoU with the Wilcoxon signed-rank test [24], both two-sided "
        "at α = 0.05.",
        indent=False,
    )
    add_p(
        doc,
        "We also score VERITAS without retraining on a balanced 5,000-face sample of the "
        "OpenForensics Test-Challenge split (2,500 real and 2,500 fake crops, seed 42, "
        "a 10% face margin, drawn across 4,783 unique images). That split contains unseen "
        "faces under harder conditions and has human-annotated manipulation polygons. "
        "Robustness is measured on the full test split under JPEG quality 50 and 30, "
        "0.5× resizing, and Gaussian blur with σ = 2. Latency and peak allocated GPU "
        "memory are measured on a single Tesla T4.",
    )


def add_results(doc):
    add_h(doc, "IV. RESULTS AND DISCUSSION", 1)
    add_h(doc, "A. Classification on the standard test split", 2)
    add_p(
        doc,
        "Table III lists the four models. VERITAS has the highest accuracy, F1, and "
        "precision. Most of its gain over Baseline EfficientNet-B7 comes from real faces: "
        "967 false positives against 1,300, and 171 false negatives against 152. Its "
        "ROC-AUC is 0.9733 and its F1 is 0.903. Fig. 2 shows the same counts as confusion "
        "matrices.",
        indent=False,
    )
    add_table(
        doc,
        ["Model", "Acc.", "F1", "Prec.", "Rec.", "FP", "FN"],
        [
            ["Baseline EfficientNet-B7", "86.69", "0.880", "0.804", "0.972", "1300", "152"],
            ["Multi-stream (no seg.)", "86.82", "0.881", "0.806", "0.972", "1285", "152"],
            ["Segmentation (no m.-s.)", "86.88", "0.882", "0.806", "0.973", "1284", "147"],
            ["VERITAS", "89.56", "0.903", "0.846", "0.969", "967", "171"],
        ],
        [2.15, 0.70, 0.60, 0.70, 0.65, 0.60, 0.60],
        "Table III. Classification on the OpenForensics test split (n = 10,905; 5,413 real, 5,492 fake). Accuracy is in percent.",
        aligns=["left"] + ["center"] * 6,
        full=True,
        size=8,
    )
    add_p(
        doc,
        "Table IV gives the paired tests. VERITAS significantly outperforms Baseline "
        "EfficientNet-B7: it corrects 497 of the baseline’s errors and introduces 183 new "
        f"ones (p = {P_MC}). It also beats both single-component models (p = {P_MS} against "
        f"multi-stream and p = {P_SEG} against segmentation-only). Neither component on its "
        "own differs significantly from the baseline. Multi-stream reaches 86.82% "
        "(p = 0.402) and segmentation-only reaches 86.88% (p = 0.209), against 86.69%. "
        "Under this "
        "comparison, the improvement appears only when both components are present. That "
        "reading is qualified in Section IV-F, because VERITAS did not use the same "
        "training recipe, and in Section IV-B, because fusion does not beat the SRM expert "
        "inside the final model.",
        indent=False,
    )
    add_table(
        doc,
        ["A", "B", "A only", "B only", "p"],
        [
            ["Baseline B7", "Multi-stream", "132", "147", "0.402"],
            ["Baseline B7", "Seg. only", "116", "137", "0.209"],
            ["Multi-stream", "VERITAS", "175", "474", P_MS],
            ["Seg. only", "VERITAS", "177", "470", P_SEG],
            ["Baseline B7", "VERITAS", "183", "497", P_MC],
            ["RGB expert", "Fused", "85", "126", P_RGB],
            ["Fused", "SRM expert", "19", "22", "0.755"],
        ],
        [1.45, 1.25, 0.85, 0.90, 1.15],
        "Table IV. McNemar’s exact tests on paired test-split predictions (n = 10,905). “A only” counts images that A classifies correctly and B does not. The last row is not significant: fusion does not beat the SRM expert.",
        aligns=["left", "left", "center", "center", "center"],
        full=True,
        size=8,
    )
    add_figure(
        doc,
        ASSET / "fig_cm.png",
        "Fig. 2. Confusion matrices for the four models on the OpenForensics test set (n = 10,905). Counts match Table III: VERITAS has 967 false positives and 171 false negatives, against 1,300 and 152 for Baseline EfficientNet-B7.",
        4.5,
        4.6,
    )
    add_h(doc, "B. What the fusion gate learned", 2)
    add_p(
        doc,
        "After training, the gate settled at α = 0.4594, so the RGB expert receives 45.9% "
        "of the gated weight and the SRM expert 54.1% (1 − α = 0.5406). This number "
        "describes how the two logits are mixed. It is not, by itself, a measure of each "
        "branch’s importance, and it does not include the residual term in (2).",
        indent=False,
    )
    add_p(
        doc,
        "Comparing outputs on the same images is the direct check (Table XI). Fusion raises "
        f"test accuracy from the RGB expert’s 89.19% (AUC 0.9729) to 89.56% (126 corrections "
        f"against 85 regressions, p = {P_RGB}). The SRM expert alone reaches 89.59% accuracy "
        "and ROC-AUC 0.9626. Against that expert, fusion is correct on 19 images where the "
        "expert is wrong and wrong on 22 images where the expert is correct (41 discordant "
        "pairs, p = 0.755). The paired test does not reject equality, so we do not claim "
        "that fusion improves on the SRM expert. The fused ROC-AUC (0.9733) is higher than "
        "the SRM expert’s 0.9626, but that is a threshold-free summary, not a significant "
        "accuracy gain. The two expert logits are highly correlated (0.966). Because the "
        "SRM expert pools under the predicted mask, its score reflects the residual features "
        "and the mask together.",
    )
    add_p(
        doc,
        "The multi-stream ablation also carried a local FFT branch over 32-pixel patches. "
        "Its learned gate weight stayed near zero (0.007), so the final model drops the "
        "branch. Fig. 3 shows that evaluated path, including the FFT bands, next to the "
        "baseline. The figure is a comparison of the streams that were tested. It is not "
        "a diagram of the finalized network in Fig. 1. A near-zero gate weight says the "
        "FFT stream went unused in this configuration. It does not show that frequency "
        "information has no value for the task.",
    )
    add_figure(
        doc,
        ASSET / "fig_srm.png",
        "Fig. 3. Multi-stream comparison on one face. The baseline (top) has no SRM and no FFT and returns a label only. The lower row is the path that was evaluated: color SRM residual, local FFT bands, and a mask. The FFT branch received gate weight 0.007 and was then pruned. Finalized VERITAS keeps the SRM residual and the mask (Fig. 1) and does not use the FFT stream.",
        6.7,
        3.6,
    )
    add_h(doc, "C. Localization", 2)
    add_p(
        doc,
        "Table V compares the two models with a mask head, on generated masks. On a typical "
        "image the segmentation-only model is marginally better: median Dice 0.9780 against "
        "0.9763, and median mIoU 0.9570 against 0.9537. The Wilcoxon signed-rank test finds "
        f"that paired difference consistent across the 5,492 images (Dice p = {P_DICE}, "
        f"mIoU p = {P_IOU}). The gaps are small, 0.0017 in median Dice and 0.0033 in median "
        "mIoU. VERITAS has the higher mean on both metrics (Dice 0.9464 against 0.9223, "
        "mIoU 0.9225 against 0.8998) because it produces fewer badly wrong masks. The "
        "segmentation-only model scores higher on 3,869 of the 5,492 images and VERITAS on "
        "1,623, for both Dice and mIoU, which is why the rank test favors the segmentation "
        "model even though the VERITAS mean is higher. Adding the forensic branch and the "
        "classification objective mainly helps the image-level decision and leaves mask "
        "quality close to the segmentation-only model.",
        indent=False,
    )
    add_table(
        doc,
        ["Model", "Dice med.", "Dice mean", "mIoU med.", "mIoU mean"],
        [
            ["Segmentation (no m.-s.)", "0.9780", "0.9223", "0.9570", "0.8998"],
            ["VERITAS", "0.9763", "0.9464", "0.9537", "0.9225"],
        ],
        [2.20, 0.95, 1.00, 1.00, 1.00],
        f"Table V. Agreement with generated fake-face masks on the test split (n = 5,492). Wilcoxon signed-rank p = {P_DICE} (Dice) and {P_IOU} (mIoU). Segmentation (no multi-stream) is higher on 3,869 images and VERITAS on 1,623.",
        aligns=["left"] + ["center"] * 4,
        full=True,
        size=8,
    )
    add_p(
        doc,
        "Masks on real faces need care. The median real face receives an empty mask (0.00% "
        "of pixels flagged), but 21.76% of real test faces receive a mask with at least one "
        "positive pixel, and the mean flagged share is 9.63%. A mask should therefore be "
        "read with the real-or-fake decision, not as evidence on its own. The deployed "
        "application follows that rule and draws the mask only on faces classified as fake. "
        "Fig. 4 shows one such output: the crop, the binary mask at probability 0.5, and "
        "the overlay.",
        indent=False,
    )
    add_figure(
        doc,
        ASSET / "fig_out.png",
        "Fig. 4. Output for a face the deployed system classifies as fake: (a) face crop, (b) predicted binary mask, (c) mask overlay. Pixels with mask probability of at least 0.5 form the binary mask.",
        6.4,
        2.6,
    )
    add_h(doc, "D. Test-Challenge", 2)
    add_p(
        doc,
        "Table VI reports the Test-Challenge sample. Accuracy drops from 89.56% on the "
        "standard split to 78.30%. VERITAS keeps a high recall, 0.983 (98.28%), while "
        "precision falls to 0.702. The counts are 2,457 true positives, 1,458 true negatives, "
        "1,042 false positives, and 43 false negatives. F1 is 0.819 and ROC-AUC is 0.8927. "
        "Baseline EfficientNet-B7 scores 77.92% accuracy, F1 0.812, recall 0.954, and "
        "ROC-AUC 0.8953. VERITAS leads by 0.38 percentage points in accuracy and 0.007 in "
        "F1. McNemar’s test gives p = 0.447, so that margin is not significant. The baseline "
        "AUC on this sample is slightly higher (0.8953 against 0.8927).",
        indent=False,
    )
    add_table(
        doc,
        ["Model", "Acc.", "F1", "Prec.", "Rec.", "AUC", "TP", "TN", "FP", "FN"],
        [
            ["Baseline B7", "77.92", "0.812", "—", "0.954", "0.8953", "—", "—", "—", "—"],
            ["VERITAS", "78.30", "0.819", "0.702", "0.983", "0.8927", "2457", "1458", "1042", "43"],
        ],
        [1.05, 0.58, 0.55, 0.58, 0.58, 0.68, 0.55, 0.58, 0.55, 0.48],
        "Table VI. Zero-shot classification on OpenForensics Test-Challenge (n = 5,000; 2,500 real, 2,500 fake; seed 42). VERITAS recall 0.983 is 98.28%. The accuracy gap is +0.38 percentage points (McNemar p = 0.447), not significant. Baseline precision and confusion counts were not reported and are left blank.",
        aligns=["left"] + ["center"] * 9,
        full=True,
        size=8,
    )
    add_p(
        doc,
        "Internally, the fused output beats the model’s RGB-only branch (77.06%) by 1.24 "
        f"percentage points (p = {P_CH_RGB}), a larger margin than the 0.37 percentage-point "
        f"fused-versus-RGB gap on the standard split (p = {P_RGB}). That comparison is with "
        "the RGB branch, not with the SRM expert. We do not have a Test-Challenge McNemar "
        "test of fusion against the SRM expert, and we do not extend the standard-split "
        "result (p = 0.755) into a claim about this split.",
        indent=False,
    )
    add_p(
        doc,
        "Against human-drawn polygons on the 2,500 fake faces, the masks reach a median "
        "Dice of 0.8824 (mean 0.8634) and a median mIoU of 0.7895 (mean 0.7762), with pixel "
        "recall of 95.37% and pixel precision of 80.23%. The masks tend to cover more than "
        "the annotated region, which fits training on generated masks rather than tight "
        "hand-drawn outlines. On real Test-Challenge faces the median flagged share is "
        "again 0.00%, but 40.68% receive a nonempty mask and the mean positive-pixel "
        "fraction is 23.61%, about twice the 21.76% nonempty rate and 9.63% mean flagged "
        "share on the standard split.",
    )
    add_p(
        doc,
        "The Test-Challenge images come from the same collection as the training images, "
        "so these results measure generalization to new faces and harder conditions inside "
        "one benchmark family. They are consistent with the model using manipulation traces "
        "rather than incidental properties of one split: the masks align with annotated "
        "edits, the fused output helps more against the RGB branch on the harder sample, "
        "and accuracy holds under recompression (Section IV-E). A stronger test would use "
        "separately collected datasets, faces made by diffusion models, and photographs "
        "taken outside any benchmark, with detection and mask scores given separately.",
    )
    add_h(doc, "E. Robustness and inference cost", 2)
    add_p(
        doc,
        "Table VII shows VERITAS under four degradations of the full test split. JPEG "
        "recompression and halving the resolution change accuracy by at most 1.15 "
        "percentage points, and ROC-AUC stays between 0.9687 and 0.9730. Gaussian blur "
        "with σ = 2 is the failure case. Accuracy drops by 8.46 percentage points to "
        "81.10%, recall falls to 0.685, and false negatives rise to 1,728 (from 171 on "
        "the clean test). Mean fake-mask Dice falls to 0.6815. That pattern fits blur "
        "suppressing the high-frequency residuals that SRM uses. Heavily blurred inputs "
        "should be treated as low-confidence.",
        indent=False,
    )
    add_table(
        doc,
        ["Condition", "Acc.", "Prec.", "Recall", "F1", "AUC", "FN", "Dice"],
        [
            ["Clean", "89.56", "0.846", "0.969", "0.9034", "0.9733", "171", "0.9464"],
            ["JPEG Q50", "89.73", "0.851", "0.966", "0.9045", "0.9720", "189", "0.9435"],
            ["JPEG Q30", "89.44", "0.844", "0.969", "0.9023", "0.9730", "172", "0.9467"],
            ["Resize 0.5×", "90.71", "0.891", "0.930", "0.9098", "0.9687", "385", "0.9087"],
            ["Blur σ = 2", "81.10", "0.919", "0.685", "0.7851", "0.8941", "1728", "0.6815"],
        ],
        [1.15, 0.62, 0.62, 0.68, 0.68, 0.68, 0.55, 0.68],
        "Table VII. VERITAS under post-processing on the test split (n = 10,905 per condition). Precision, recall, and FN are the extended counts (thesis Table E.2). F1, AUC, and mean fake-face Dice follow the main robustness table. Blur at σ = 2 is the only large drop.",
        aligns=["left"] + ["center"] * 7,
        full=True,
        size=8,
    )
    add_p(
        doc,
        "Table VIII lists inference cost on one Tesla T4. The reference models were timed "
        "in FP32 over 4,000 images at batch size 4: baseline 63.29 ms and 859 MB, "
        "multi-stream 68.99 ms and 916 MB, and segmentation-only 70.79 ms and 862 MB. "
        "VERITAS was timed with automatic mixed precision (FP16) as the mean of five "
        "forward passes after one warm-up, excluding preprocessing. At batch size 4 it "
        "runs at 42.73 ms per image and 936 MB peak (170.90 ms per batch of 4). At batch "
        "size 1 it runs at 54.47 ms and 535 MB. Because the precisions differ, the lower "
        "VERITAS latency is not a like-for-like speedup over the FP32 baseline. All "
        "timings come from a T4. Latency on CPUs, consumer graphics cards, and edge "
        "devices has not been measured.",
        indent=False,
    )
    add_table(
        doc,
        ["Model", "Precision", "Batch", "ms/image", "Peak MB"],
        [
            ["Baseline EfficientNet-B7", "FP32", "4", "63.29", "859"],
            ["Multi-stream (no seg.)", "FP32", "4", "68.99", "916"],
            ["Segmentation (no m.-s.)", "FP32", "4", "70.79", "862"],
            ["VERITAS", "FP16 (AMP)", "4", "42.73", "936"],
            ["VERITAS", "FP16 (AMP)", "1", "54.47", "535"],
        ],
        [2.15, 1.15, 0.7, 0.95, 0.9],
        "Table VIII. Inference cost on a Kaggle Tesla T4. Reference models are FP32 over 4,000 images at batch size 4. VERITAS rows are AMP fp16 means of five passes after warm-up. The two precisions are not a like-for-like speed comparison. Batch-4 VERITAS latency is 170.90 ms per batch.",
        aligns=["left"] + ["center"] * 4,
        full=True,
        size=8,
    )
    add_h(doc, "F. Limitations", 2)
    add_p(
        doc,
        "Training recipe. VERITAS was trained with a two-stage schedule, a larger effective "
        "batch, stronger augmentation, λ_seg = 0.50 rather than 0.25, and auxiliary expert "
        "losses, none of which the reference models received (Tables IX and X). Part of its "
        "classification gain over those models may come from training rather than from the "
        "architecture, and the ablation does not separate the two.",
        indent=False,
    )
    add_p(
        doc,
        "Single run. Each model was trained once with seed 42. The tables do not capture "
        "run-to-run variance.",
    )
    add_p(
        doc,
        "Fusion versus the SRM expert. On the standard test split the fused output and the "
        "SRM expert alone are not significantly different (p = 0.755). The gain we can "
        "support is over the RGB expert and over the reference models, not over the SRM "
        "expert by itself.",
    )
    add_p(
        doc,
        "Mask targets. Training and standard-split mask scores use generated masks, not "
        "hand annotations, so the Dice and mIoU in Table V measure agreement with those "
        "generated masks. Only the Test-Challenge scores use human-drawn polygons.",
    )
    add_p(
        doc,
        "Scope. All evaluation uses OpenForensics data and stored face crops. The Test-Challenge "
        "result is inside the same collection, and the accuracy margin there is not "
        "significant. The deployed application detects faces itself, and its end-to-end "
        "behavior under poor lighting, occlusion, or small faces has not been measured "
        "separately. Diffusion-model faces and datasets collected independently of "
        "OpenForensics are outside this study.",
    )


def add_conclusion(doc):
    add_h(doc, "V. CONCLUSION AND FUTURE WORK", 1)
    add_p(
        doc,
        "VERITAS joins forgery classification and pixel-level localization in one "
        "EfficientNet-B7 model with a gated SRM expert and a residual fusion term bounded "
        "by 0.25. On the standard OpenForensics test split it reaches 89.56% accuracy "
        f"(F1 0.903, AUC 0.9733), significantly above an EfficientNet-B7 classifier at "
        f"86.69% (p = {P_MC}), with 967 false positives against 1,300 and 171 false "
        "negatives against 152. The multi-stream and segmentation-only models do not "
        "differ significantly from that baseline (p = 0.402 and p = 0.209). Mask quality "
        "stays close to a dedicated segmentation model: a slightly lower median and a "
        "higher mean. The SRM expert alone scores 89.59% (AUC 0.9626). Fusion beats the "
        f"RGB expert (p = {P_RGB}) and does not significantly beat the SRM expert "
        "(p = 0.755). The FFT branch was evaluated, received gate weight 0.007, and was "
        "pruned.",
        indent=False,
    )
    add_p(
        doc,
        "On Test-Challenge the accuracy margin over the baseline shrinks to 0.38 percentage "
        "points and is not significant (p = 0.447), at 78.30% accuracy, F1 0.819, precision "
        "0.702, and recall 0.983. The fused output still beats the model’s own RGB branch "
        f"on that sample (p = {P_CH_RGB}). Blur at σ = 2 is the robustness failure "
        "(81.10% accuracy, recall 0.685, 1,728 false negatives).",
    )
    add_p(
        doc,
        "Four directions follow from these results: (1) tests on face-forgery datasets "
        "collected independently of OpenForensics and on diffusion-model faces, scoring "
        "detection and masks separately; (2) controlled ablations that train every variant "
        "under the same recipe and across several seeds, so architecture is not confounded "
        "with the schedule in Appendix C; (3) timing on CPUs, consumer graphics cards, and "
        "edge devices, including quantized models, at a matched precision; and (4) comparison "
        "of predicted masks against expert annotations, with closer study of nonempty masks "
        "on real faces (21.76% on the standard test, 40.68% on Test-Challenge).",
    )


def add_appendix(doc):
    add_h(doc, "APPENDIX", 1)
    add_p(
        doc,
        "This appendix condenses thesis Appendices B, C, and E and the fused-versus-expert "
        "rows of Appendix G. The inference steps are the deployed procedure. The tables "
        "keep the reported settings and counts. Curricula vitae, approval forms, and "
        "source code are omitted.",
        indent=False,
    )
    add_h(doc, "A. Inference procedure (thesis Appendix B)", 2)
    add_p(
        doc,
        "The following steps are the finalized VERITAS (v4.1) inference for one face crop, "
        "as specified for the model reported in Section IV and loaded by the deployed "
        "application.",
        indent=False,
    )
    steps = [
        "1. Letterbox the face crop to 600×600 and record the valid-canvas mask v (1 = image content, 0 = padding).",
        "2. Normalize the canvas with ImageNet mean and standard deviation to obtain x.",
        "3. Pass x through EfficientNet-B7; keep the stage 2, 5, and 7 feature maps and the 2,560-channel final map.",
        "4. Compute the 9-channel color SRM residual map from x and v, and encode it into 38×38 and 19×19 forensic feature maps.",
        "5. Predict the segmentation logits from the B7 stage maps and the 38×38 SRM map; apply a sigmoid to obtain the mask probability m.",
        "6. Compute the RGB expert logit z_rgb from the valid-area pooled final B7 map.",
        "7. Compute the forensic expert logit z_srm from mask-guided pooling of the 19×19 SRM map using m, plus mask statistics.",
        "8. Fuse the two logits with (1) and (2): z = α·z_rgb + (1 − α)·z_srm + s·tanh(r); output p = sigmoid(z).",
        "9. Classify the face as fake if p ≥ 0.5; threshold m at 0.5 inside the valid canvas to obtain the binary mask.",
    ]
    for s in steps:
        add_step(doc, s)
    add_p(
        doc,
        "Color SRM residuals use three fixed 5×5 kernels. For each RGB channel I_c and each "
        "kernel K_k, with the kernel first divided by the sum of its absolute values, "
        "SRM_c,k = tanh(I_c ∗ K_k) · erode_5(v). The numeric kernels are thesis Table B.2 "
        "and are not redrawn here. The fusion parameters are α = 0.35 + 0.30·σ(a) and "
        "s = 0.25·tanh(b), and r reads [z_rgb, z_srm, |z_rgb − z_srm|, mask statistics]. "
        "The training loss in Appendix B is (3), with λ_seg = 0.50.",
        indent=False,
        size=9,
    )
    add_h(doc, "B. Training settings (thesis Appendix C)", 2)
    add_p(
        doc,
        "Table IX is thesis Table C.1. Baseline EfficientNet-B7 uses the shared reference "
        "configuration. Finalized VERITAS uses the two-stage protocol. Both see the same "
        "140,002 training images and the same 600×600 letterboxed input.",
        indent=False,
    )
    add_table(
        doc,
        ["Setting", "Baseline EfficientNet-B7", "VERITAS (final)"],
        [
            ["Training images", "OpenForensics Train (140,002)", "OpenForensics Train (140,002)"],
            ["Input size", "600×600 letterboxed", "600×600 letterboxed"],
            ["Optimizer", "AdamW", "AdamW"],
            ["New-module learning rate", f"1×{xp(-4)}", f"Stage 1: 3×{xp(-4)}; Stage 2: 1.5×{xp(-4)}"],
            ["Backbone learning rate", f"1×{xp(-5)} (0.1×)", f"Stage 1: frozen; Stage 2: 1.5×{xp(-5)} (0.1×)"],
            ["Weight decay", f"1×{xp(-4)}", f"1×{xp(-4)}"],
            ["Schedule", "5% linear warmup, then cosine", "Stage 1: cosine; Stage 2: 5% warmup, then cosine"],
            ["Epochs", "3", "1 warmup + 2 fine-tuning"],
            ["Batch size", "4 (no accumulation)", "16 effective (4 per GPU × 2 × 2 steps)"],
            ["Hardware", "1 × Tesla T4 (Kaggle)", "2 × Tesla T4, DDP (Kaggle)"],
            ["Mixed precision", "On", "On"],
            ["Backbone BatchNorm", "Frozen statistics", "Frozen statistics"],
            ["Loss weights", "λ_cls = 1.0", "λ_cls = 1.0, λ_rgb = 0.50, λ_aux = 0.50, λ_seg = 0.50, Dice weight 1.0"],
            ["Checkpoint selection", "Highest validation accuracy", "Highest accuracy on 8,000 stratified validation images"],
            ["Thresholds", "Classification 0.5", "Classification 0.5; mask 0.5"],
            ["Seed", "42", "42"],
        ],
        [1.55, 2.45, 2.85],
        "Table IX. Training settings of the deployed models (thesis Table C.1). The reference models in Section III-D use the baseline column. VERITAS uses the right column.",
        aligns=["left", "left", "left"],
        full=True,
        size=8,
    )
    add_table(
        doc,
        ["Augmentation", "Baseline", "VERITAS", "Parameters"],
        [
            ["Brightness/contrast", "50%", "45%", "Gain ±15%, offset ±12 intensity levels, RGB crop only"],
            ["Downscale", "—", "25%", "Scale 0.65–0.95, then resized back"],
            ["Gaussian blur", "—", "20%", "Kernel 3×3 or 5×5"],
            ["JPEG compression", "—", "45%", "Quality 45–95"],
            ["Horizontal flip", "50%", "50%", "Crop, mask, and valid-canvas mask flipped together"],
        ],
        [1.45, 0.75, 0.75, 3.7],
        "Table X. Training-time augmentation on the train split only (thesis Table C.2). The baseline column is also the augmentation used by the other reference models.",
        aligns=["left", "center", "center", "left"],
        full=True,
        size=8,
    )
    add_h(doc, "C. Experts and the fusion test (thesis Appendix E and G)", 2)
    add_p(
        doc,
        "Table XI is thesis Table E.1, the clean test split (n = 10,905). Table XII is "
        "the fused-versus-expert portion of thesis Table G.1. The SRM row is the result "
        "that blocks an overclaim: fusion is not significantly more accurate than the SRM "
        "expert alone.",
        indent=False,
    )
    add_table(
        doc,
        ["Output", "Accuracy", "ROC-AUC"],
        [
            ["Fused VERITAS (reported model)", "89.56%", "0.9733"],
            ["RGB expert only", "89.19%", "0.9729"],
            ["SRM forensic expert only", "89.59%", "0.9626"],
        ],
        [3.30, 1.25, 1.25],
        "Table XI. Fused model and its two experts on the clean test set (thesis Table E.1). Learned weights: α = 0.4594 (RGB) and 1 − α = 0.5406 (SRM). Correlation of the two expert logits: 0.966.",
        aligns=["left", "center", "center"],
        full=True,
        size=8,
    )
    add_table(
        doc,
        ["Comparison", "Only fused correct", "Only expert correct", "Pairs", "p", "Reject H0?"],
        [
            ["Fused vs RGB expert", "126", "85", "211", P_RGB, "Yes (favors fused)"],
            ["Fused vs SRM expert", "19", "22", "41", "0.755", "No"],
        ],
        [1.55, 1.05, 1.15, 0.6, 0.85, 1.25],
        "Table XII. McNemar’s exact tests of the fused output against each expert (thesis Table G.1), OpenForensics test, n = 10,905, α = 0.05. Fused versus SRM is not significant (19 vs 22).",
        aligns=["left", "center", "center", "center", "center", "left"],
        full=True,
        size=8,
    )


REFS = [
    "[1] L. Guarnera, O. Giudice, and S. Battiato, “Level up the deepfake detection: A method to effectively discriminate images generated by GAN architectures and diffusion models,” in Intelligent Systems and Applications. Springer Nature Switzerland, 2024, pp. 615–625.",
    "[2] T. Say, M. Alkan, and A. Kocak, “Advancing GAN deepfake detection: Mixed datasets and comprehensive artifact analysis,” Applied Sciences, vol. 15, no. 2, p. 923, 2025.",
    "[3] L. Verdoliva, “Media forensics and deepfakes: An overview,” IEEE Journal of Selected Topics in Signal Processing, vol. 14, no. 5, pp. 910–932, 2020.",
    "[4] R. Tolosana, R. Vera-Rodriguez, J. Fierrez, A. Morales, and J. Ortega-Garcia, “Deepfakes and beyond: A survey of face manipulation and fake detection,” Information Fusion, vol. 64, pp. 131–148, 2020.",
    "[5] S. Pashine, S. Mandiya, P. Gupta, and R. Sheikh, “Deep fake detection: Survey of facial manipulation detection solutions,” arXiv preprint, 2021. [Online]. Available: https://arxiv.org/abs/2106.12605",
    "[6] B. Li, J. Sun, C. M. Poskitt, and X. Wang, “How generalizable are deepfake image detectors? An empirical study,” arXiv preprint, 2023. [Online]. Available: https://arxiv.org/abs/2308.04177",
    "[7] V. Hassija, V. Chamola, A. Mahapatra, A. Singal, D. Goel, K. Huang, S. Scardapane, I. Spinelli, M. Mahmud, and A. Hussain, “Interpreting black-box models: A review on explainable artificial intelligence,” Cognitive Computation, vol. 16, no. 1, pp. 45–74, 2023.",
    "[8] H. Qian, L. Xia, R. Ge, Y. Fan, Q. Wang, and Z. Jing, “From black boxes to glass boxes: Explainable AI for trustworthy deepfake forensics,” Cryptography, vol. 9, no. 4, p. 61, 2025.",
    "[9] M. Tan and Q. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in Proceedings of the 36th International Conference on Machine Learning, ser. Proceedings of Machine Learning Research, K. Chaudhuri and R. Salakhutdinov, Eds., vol. 97. PMLR, 9–15 Jun. 2019, pp. 6105–6114.",
    "[10] L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, “Encoder-decoder with atrous separable convolution for semantic image segmentation,” in Computer Vision—ECCV 2018. Springer International Publishing, 2018, pp. 833–851.",
    "[11] T.-N. Le, H. H. Nguyen, J. Yamagishi, and I. Echizen, “OpenForensics: Large-scale challenging dataset for multi-face forgery detection and segmentation in-the-wild,” in 2021 IEEE/CVF International Conference on Computer Vision (ICCV). IEEE, 2021, pp. 10097–10107.",
    "[12] K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” arXiv preprint, 2014. [Online]. Available: https://arxiv.org/abs/1409.1556",
    "[13] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). IEEE, 2016, pp. 770–778.",
    "[14] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, “Rethinking the Inception architecture for computer vision,” in 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). IEEE, 2016, pp. 2818–2826.",
    "[15] S. A. Eilia, A. Y. Ahmed, M. M. Abdelrahman, and A. M. Abdelazeem, “Deep learning-based classification of real and fake images using transfer learning with EfficientNet,” Computational Discovery and Intelligent Systems, vol. 1, no. 2, pp. 18–25, 2025.",
    "[16] J. Gao, Z. Xia, G. L. Marcialis, C. Dang, J. Dai, and X. Feng, “Deepfake detection based on high-frequency enhancement network for highly compressed content,” Expert Systems with Applications, vol. 249, p. 123732, 2024.",
    "[17] H. H. Nguyen, F. Fang, J. Yamagishi, and I. Echizen, “Multi-task learning for detecting and segmenting manipulated facial images and videos,” in 2019 IEEE 10th International Conference on Biometrics Theory, Applications and Systems (BTAS). IEEE, 2019, pp. 1–8.",
    "[18] X. Hao, L. Shao, X. He, and X. Zheng, “ME: Multi-task edge-enhanced for image forgery localization,” in Proceedings of the 2024 7th International Conference on Image and Graphics Processing. ACM, 2024, pp. 327–333.",
    "[19] M. Tanfoni, E. G. Ceroni, N. Pancino, M. Bianchini, and M. Maggini, “Facial segmentation in deepfake classification: A transfer learning approach,” Procedia Computer Science, vol. 246, pp. 4160–4168, 2024.",
    "[20] S. S. Nair, V. Sowmya, E. A. Gopalakrishnan, S. Gupta, and N. Khanna, “Effect of segmentation on skin lesion classification using multi-scale convolution neural networks,” in 2024 IEEE 21st India Council International Conference (INDICON). IEEE, 2024, pp. 1–6.",
    "[21] J. Fridrich and J. Kodovsky, “Rich models for steganalysis of digital images,” IEEE Transactions on Information Forensics and Security, vol. 7, no. 3, pp. 868–882, 2012.",
    "[22] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in International Conference on Learning Representations, 2019. [Online]. Available: https://arxiv.org/abs/1711.05101",
    "[23] Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” Psychometrika, vol. 12, no. 2, pp. 153–157, 1947.",
    "[24] F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, p. 80, 1945.",
]


def add_refs(doc):
    add_h(doc, "ACKNOWLEDGMENT", 1)
    add_p(
        doc,
        "The authors thank Asst. Prof. Cecil Jose A. Delfinado, their thesis adviser, for his guidance on this work.",
        indent=False,
    )
    add_h(doc, "REFERENCES", 1)
    for ref in REFS:
        p = doc.add_paragraph()
        style_paragraph(
            p,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            before=0,
            after=1,
            hanging=16,
            line=1.0,
        )
        set_run_font(p.add_run(ref), SERIF, 8)


def plain_text(docx_path: Path) -> str:
    xml = zipfile.ZipFile(docx_path).read("word/document.xml").decode("utf-8")
    import re
    text = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<w:tab[^>]*/>", "\t", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text


REQUIRED = [
    "89.56",
    "0.903",
    "0.9733",
    "86.69",
    "967",
    "171",
    "1300",
    "152",
    "86.82",
    "0.402",
    "86.88",
    "0.209",
    "0.4594",
    "45.9%",
    "54.1%",
    "89.19",
    "89.59",
    "0.9626",
    "0.755",
    "0.9780",
    "0.9570",
    "0.9763",
    "0.9537",
    "0.9464",
    "0.9225",
    "78.30",
    "0.819",
    "0.702",
    "98.28",
    "0.8927",
    "2457",
    "1458",
    "1042",
    "0.447",
    "0.8824",
    "0.8634",
    "0.7895",
    "0.7762",
    "95.37",
    "80.23",
    "40.68",
    "23.61",
    "0.007",
    "42.73",
    "54.47",
    "535",
    "63.29",
    "68.99",
    "70.79",
    "936",
    "859",
    "0.685",
    "1728",
    "0.9008",
    "0.8228",
    "0.8344",
    "0.6809",
    "Fig. 1.",
    "Fig. 2.",
    "Fig. 3.",
    "Fig. 4.",
    "Table I.",
    "Table IX.",
    "Table X.",
    "Table XI.",
    "Table XII.",
    "0.25",
]


def audit(docx_path: Path):
    text = plain_text(docx_path)
    missing = [s for s in REQUIRED if s not in text]
    # captions must not be the paragraph immediately before a table; we only
    # check that each caption string exists. Position is checked on the PDF.
    print("audit missing", missing if missing else "none")
    return missing


def build():
    doc = new_doc()
    add_front(doc)
    add_intro(doc)
    add_related(doc)
    add_method(doc)
    add_results(doc)
    add_conclusion(doc)
    add_appendix(doc)
    add_refs(doc)
    end = doc.add_section(WD_SECTION.CONTINUOUS)
    page_setup(end, 2)
    doc.save(OUT)
    print("saved", OUT)
    return audit(OUT)


def export_pdf():
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(str(OUT), ReadOnly=False, AddToRecentFiles=False)
        # 17 = wdFormatPDF
        doc.SaveAs2(str(PDF_OUT), FileFormat=17)
        pages = doc.ComputeStatistics(2)
        print("word pages", pages)
    finally:
        if doc is not None:
            doc.Close(False)
        word.Quit()
    print("saved", PDF_OUT)


if __name__ == "__main__":
    missing = build()
    if missing:
        sys.exit(1)
    if "--docx-only" not in sys.argv:
        export_pdf()
