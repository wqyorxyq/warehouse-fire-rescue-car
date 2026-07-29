from __future__ import annotations

import csv
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DOCX = Path(
    r"Z:\Codex\home\skills\artifact-template-computer-engineering-practice-report\assets\reference.docx"
)
WORK_DIR = ROOT / ".codex_report_work" / "yolo_face_chapter_doc"
YOLO_WORK = ROOT / ".codex_report_work" / "yolo_face_rescue"
ASSETS = YOLO_WORK / "report_assets"
OUT_DOCX = ROOT / "YOLO正脸识别训练与验证章节.docx"


def set_run_font(run, size_pt: float | None = None, bold: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold


def set_paragraph_font(paragraph, size_pt: float = 10.5) -> None:
    for run in paragraph.runs:
        set_run_font(run, size_pt)


def set_cell_text(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_run_font(run, 9.5, bold)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_widths(table, widths_cm: list[float]) -> None:
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            cell = row.cells[idx]
            cell.width = Cm(width)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(Cm(width).twips)))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def clear_body(doc: Document) -> None:
    body = doc._body._element
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)

    for style_name, size, color, bold in [
        ("Heading 1", 16, RGBColor(0x1F, 0x4E, 0x79), True),
        ("Heading 2", 13, RGBColor(0x1F, 0x4E, 0x79), True),
        ("Heading 3", 11.5, RGBColor(0x2F, 0x55, 0x7F), True),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = bold


def add_body_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run(text)
    set_run_font(run, 10.5)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(text)
    set_run_font(run, 9.5)
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def add_picture(doc: Document, image_name: str, width_in: float, caption: str) -> None:
    path = ASSETS / image_name
    if not path.exists():
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    add_caption(doc, caption)


def add_metrics_table(doc: Document) -> None:
    rows = list(csv.DictReader((YOLO_WORK / "before_after_image_level_metrics.csv").open(encoding="utf-8-sig")))
    selected = [
        row
        for row in rows
        if row["split"] == "test"
        and row["method"] in {"before_yolo11n_coco_person", "after_custom_yolo_front_face"}
    ]
    labels = {
        "before_yolo11n_coco_person": "训练前：YOLO11n COCO person",
        "after_custom_yolo_front_face": "训练后：自定义 front_face",
    }
    table = doc.add_table(rows=1 + len(selected), cols=5)
    table.style = "Table Grid"
    headers = ["我比较的方法", "准确率", "召回率", "反面误检率", "图像级结论"]
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_shading(table.rows[0].cells[i], "D9EAF7")
    for row_idx, row in enumerate(selected, start=1):
        fpr = float(row["false_positive_rate"])
        conclusion = "我观察到该基线会把反面手脚当作 person 框出。" if fpr > 0 else "我没有在反面手脚样本上得到误检框。"
        values = [
            labels[row["method"]],
            f"{float(row['accuracy']) * 100:.1f}%",
            f"{float(row['recall']) * 100:.1f}%",
            f"{fpr * 100:.1f}%",
            conclusion,
        ]
        for i, value in enumerate(values):
            align = WD_ALIGN_PARAGRAPH.CENTER if i in {1, 2, 3} else WD_ALIGN_PARAGRAPH.LEFT
            set_cell_text(table.rows[row_idx].cells[i], value, align=align)
    set_table_widths(table, [5.0, 2.2, 2.2, 2.4, 5.3])
    doc.add_paragraph()


def add_dataset_table(doc: Document) -> None:
    table = doc.add_table(rows=3, cols=4)
    table.style = "Table Grid"
    headers = ["我使用的数据", "数量", "我赋予的语义", "我采用的标注方式"]
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_cell_shading(table.rows[0].cells[i], "D9EAF7")
    data = [
        ["正面数据集", "74 张", "正脸目标域", "我只标注 `front_face` 面部框，不标注人体、手脚和背景。"],
        ["反面数据集", "27 张", "人体局部硬负样本", "我生成空标签，使模型学习“手脚或背面人体不等于正脸”。"],
    ]
    for r, values in enumerate(data, start=1):
        for c, value in enumerate(values):
            align = WD_ALIGN_PARAGRAPH.CENTER if c == 1 else WD_ALIGN_PARAGRAPH.LEFT
            set_cell_text(table.rows[r].cells[c], value, align=align)
    set_table_widths(table, [3.8, 2.0, 3.5, 7.8])
    doc.add_paragraph()


def build() -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REFERENCE_DOCX, OUT_DOCX)
    doc = Document(OUT_DOCX)
    clear_body(doc)
    configure_styles(doc)

    for section in doc.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
        section.header_distance = Cm(1.2)
        section.footer_distance = Cm(1.2)

    h1 = doc.add_heading("第4章 我完成的 YOLO 正脸识别训练与验证", level=1)
    h1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4.1 我对识别任务边界的限定", level=2)
    add_body_para(
        doc,
        "我在本项目中把视觉识别任务收敛为单一目标：只识别打印图中的正脸，并且不把反面数据集中的手、脚、手臂或背面人体局部误判为人员正脸。"
        "这个边界服务于仓库火灾巡检与人员救援小车的触发逻辑；当我需要让小车对人员进行响应时，我希望触发条件来自清晰正脸，而不是来自任意人体纹理。"
    )
    add_body_para(
        doc,
        "因此，我没有沿用通用 COCO `person` 类作为最终目标，而是重新构造了 `front_face` 单类数据集。"
        "我把反面图片全部作为空标签硬负样本加入训练，让模型在训练阶段就见过容易混淆的手脚画面。"
    )
    add_dataset_table(doc)
    add_picture(
        doc,
        "semantic_analysis_montage.png",
        5.65,
        "图4-1 我对正面正脸与反面手脚硬负样本进行语义区分",
    )

    doc.add_heading("4.2 我完成的数据标注与语义预处理", level=2)
    add_body_para(
        doc,
        "我先使用 OpenCV 正脸级联、CLAHE 对比度增强、眼睛校验和多级联一致性筛选进行自动预标注。"
        "对于大角度连续拍摄样本，我再用 SIFT 相邻模板匹配补齐侧拍正脸；极少数极端侧视样本，我用连续序列插值进行人工核查式补齐。"
    )
    add_body_para(
        doc,
        "我同步输出了 X-AnyLabeling/LabelMe JSON 与 YOLO txt 两种标注格式。这样既能在 X-AnyLabeling 软件中复核标注，也能直接送入 Ultralytics YOLO 训练流程。"
        "最终，我得到正面 74 张、反面 27 张的可训练数据，其中反面样本全部保持空标签。"
    )
    add_picture(
        doc,
        "annotation_process_montage.png",
        5.65,
        "图4-2 我生成并复核的 `front_face` 预标注效果",
    )

    doc.add_heading("4.3 我采用的 YOLO 训练流程", level=2)
    add_body_para(
        doc,
        "我使用本机已有的 `yolo11n.pt` 作为迁移学习起点，在 Python 3.12、PyTorch 2.11 和 CUDA 环境下训练 80 个 epoch。"
        "我把训练输入尺寸设置为 640，批量大小设置为 8，并使用轻量的数据增强来覆盖打印纸角度、尺度和光照变化。"
    )
    add_body_para(
        doc,
        "训练过程中，验证集的 precision、recall 和 mAP50 很快稳定到较高水平。"
        "我最终选择验证表现最好的 `best.pt` 作为本章模型，并把训练日志、曲线图和权重文件保存在项目工作目录中，便于后续写入完整工程报告。"
    )
    add_picture(
        doc,
        "training_metrics_dashboard.png",
        5.20,
        "图4-3 我记录的训练曲线、验证指标与图像级对比结果",
    )

    doc.add_heading("4.4 我对训练前后误检情况的验证", level=2)
    add_body_para(
        doc,
        "我使用图像级 TP、FP、TN、FN 来验证模型是否真正解决了反面手脚误检问题。"
        "训练前，通用 `person` 基线会把测试集中的反面手脚全部误检为人体；训练后，自定义 `front_face` 模型在测试集反面样本上的误检率降为 0。"
    )
    add_metrics_table(doc)
    add_picture(
        doc,
        "before_after_detection_montage.png",
        5.65,
        "图4-4 我对比训练前 `person` 框与训练后 `front_face` 框的效果",
    )

    doc.add_heading("4.5 我得到的工程结论", level=2)
    add_body_para(
        doc,
        "我最终在全量 101 张图片上得到 99.0% 的图像级准确率，并且在 27 张反面手脚样本上没有出现正脸误检。"
        "在测试集上，我得到 93.3% 的准确率和 0.0% 的反面误检率；唯一漏检来自一张极端侧视打印图，画面中的正脸只剩很窄的侧边。"
    )
    add_body_para(
        doc,
        "从工程角度看，我认为该模型已经满足本项目“识别正面正脸、排除反面人体局部”的核心要求。"
        "后续如果要部署到小车端，我会把 `best.pt` 接入现有视觉线程，并保留置信度阈值、连续帧确认和 OpenCV 兜底检测三层约束，避免单帧偶然误报直接触发救援流程。"
    )

    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    print(build())
