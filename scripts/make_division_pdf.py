"""Create the standalone one-person division disclosure PDF."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "report/project/fonts"
OUT = ROOT / "deliverables"
OUT.mkdir(exist_ok=True)
OUTFILE = OUT / "分工说明_24371380_刘凯文.pdf"

pdfmetrics.registerFont(TTFont("SimSunCourse", str(FONTS / "Simsun.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("SimHeiCourse", str(FONTS / "SimHei.ttf")))

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EAF1F8")
GREY = colors.HexColor("#555555")

styles = getSampleStyleSheet()
title = ParagraphStyle("TitleCN", parent=styles["Normal"], fontName="SimHeiCourse", fontSize=22, leading=31, alignment=TA_CENTER, textColor=NAVY, spaceAfter=4)
subtitle = ParagraphStyle("SubtitleCN", parent=styles["Normal"], fontName="SimSunCourse", fontSize=11.5, leading=18, alignment=TA_CENTER, textColor=GREY)
h = ParagraphStyle("H", parent=styles["Normal"], fontName="SimHeiCourse", fontSize=13, leading=21, textColor=BLUE, spaceBefore=7, spaceAfter=5)
body = ParagraphStyle("BodyCN", parent=styles["Normal"], fontName="SimSunCourse", fontSize=10.6, leading=19.5, alignment=TA_LEFT, firstLineIndent=21.2, wordWrap="CJK", textColor=colors.HexColor("#1A1A1A"))
small = ParagraphStyle("SmallCN", parent=body, fontSize=9.6, leading=17, textColor=GREY, firstLineIndent=0)
cell = ParagraphStyle("CellCN", parent=body, fontSize=10.4, leading=16.5, alignment=TA_CENTER, firstLineIndent=0)
cell_left = ParagraphStyle("CellLeft", parent=cell, alignment=TA_LEFT)
cell_header = ParagraphStyle("Header", parent=cell, fontName="SimHeiCourse", textColor=colors.white)
cell_label = ParagraphStyle("Label", parent=cell, fontName="SimHeiCourse", textColor=NAVY)


def P(text, sty=body):
    return Paragraph(text, sty)


def footer(canvas, doc):
    canvas.saveState()
    w, hgt = A4
    canvas.setStrokeColor(colors.HexColor("#B8C7D9"))
    canvas.setLineWidth(0.5)
    canvas.line(21 * mm, 18 * mm, w - 21 * mm, 18 * mm)
    canvas.setFont("SimSunCourse", 8.5)
    canvas.setFillColor(GREY)
    canvas.drawString(21 * mm, 12 * mm, "数据挖掘导论2026课程大作业 · 小组分工明细")
    canvas.drawRightString(w - 21 * mm, 12 * mm, "1 / 1")
    canvas.restoreState()


def build():
    doc = SimpleDocTemplate(str(OUTFILE), pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm, topMargin=20 * mm, bottomMargin=23 * mm, title="数据挖掘导论2026课程大作业 小组分工明细", author="刘凯文")
    story = []
    story.append(P("小组分工明细", title))
    story.append(P("数据挖掘导论 2026 课程大作业 · 单人成组", subtitle))
    story.append(Spacer(1, 7))
    # thin rule
    rule = Table([[""]], colWidths=[doc.width], rowHeights=[1.3])
    rule.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BLUE), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.append(rule)
    story.append(Spacer(1, 12))
    story.append(P("一、基本信息", h))
    info = [
        [P("课程名称", cell_label), P("数据挖掘导论", cell), P("作业名称", cell_label), P("2026 课程大作业", cell)],
        [P("姓名", cell), P("刘凯文", cell), P("学号", cell), P("24371380", cell)],
        [P("组队方式", cell), P("单人成组（共 1 人）", cell_left), P("完成日期", cell), P("2026 年 12 月 21 日", cell)],
    ]
    t = Table(info, colWidths=[doc.width * x for x in [0.16, 0.34, 0.16, 0.34]])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BACKGROUND", (0, 0), (0, 0), LIGHT), ("BACKGROUND", (2, 0), (2, 0), LIGHT),
        ("BACKGROUND", (0, 1), (0, 1), LIGHT), ("BACKGROUND", (2, 1), (2, 1), LIGHT),
        ("BACKGROUND", (0, 2), (0, 2), LIGHT), ("BACKGROUND", (2, 2), (2, 2), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#9FB6CD")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 11))
    story.append(P("二、分工明细（姓名 + 工作量百分比）", h))
    rows = [
        [P("姓名", cell_header), P("学号", cell_header), P("负责内容", cell_header), P("工作量占比", cell_header)],
        [P("刘凯文", cell), P("24371380", cell), P("四个必做任务（图像聚类、图像异常检测、时间序列预测、无监督疾病判断）、拓展一、代码与报告；独立完成全部工作", cell_left), P("<b>100%</b>", cell)],
        [P("合计", cell_label), P("1 人", cell_label), P("无其他组员", cell_label), P("<b>100%</b>", cell_label)],
    ]
    t2 = Table(rows, colWidths=[doc.width * x for x in [0.15, 0.19, 0.48, 0.18]], repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("BACKGROUND", (0, 2), (-1, 2), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#9FB6CD")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 11))
    story.append(P("三、分工说明", h))
    story.append(P("本小组为单人成组，不存在跨成员的任务拆分或代做情形。本人独立完成了以下工作："))
    story.append(Spacer(1, 1))
    items = [
        "（1）<b>四个必做任务。</b>完成图像无监督聚类的特征提取、聚类与评价；完成图像异常检测的局部块特征记忆库、折外阈值校准与结果分析；完成 CO<sub>2</sub> 时间序列的数据清洗、标准化、滑动窗口划分、LightGBM 建模与误差分析；完成甲状腺数据仅由正常样本训练的无监督疾病判断与评价。",
        "（2）<b>拓展任务。</b>选择并完成拓展一“跨模态异常检测”，比较图像与表格异常任务的异同，提出统一证据接口与共形校准框架，并完成原型验证及分布偏移失败案例分析。",
        "（3）<b>代码、报告与提交材料。</b>负责数据检查、实验设计、程序实现与调试、图表绘制、LaTeX 报告撰写、代码仓库整理及压缩包制作。",
    ]
    for x in items:
        story.append(P(x))
        story.append(Spacer(1, 2))
    story.append(Spacer(1, 7))
    story.append(P("本人确认上述分工与工作量占比真实、完整；全部工作由刘凯文（学号 24371380）独立完成，工作量合计 100%。", body))
    story.append(Spacer(1, 16))
    # confirmation box
    confirm = Table([[P("姓名：刘凯文　　　　学号：24371380　　　　工作量占比：100%", cell), P("日期：2026 年 12 月 21 日", cell)]], colWidths=[doc.width * 0.57, doc.width * 0.43])
    confirm.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9FB6CD")), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFD")), ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(confirm)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("saved", OUTFILE)


if __name__ == "__main__":
    build()
