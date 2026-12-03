"""Thư viện dựng báo cáo .docx theo ĐÚNG định dạng của BaoCao_Phan1_Phan2_NhacCuBoHoi.docx
(Times New Roman 13, Heading 1–3, đoạn thân căn đều thụt đầu dòng 1 cm, bảng viền đơn tiêu đề tô D9E2F3,
chú thích bảng đặt TRÊN bảng, chú thích hình đặt DƯỚI hình, bullet numId=2, tài liệu tham khảo numId=4)."""
import copy, re
from pathlib import Path
import docx
from docx.shared import Emu
from docx.oxml import parse_xml
from docx.oxml.ns import qn, nsdecls
from xml.sax.saxutils import escape

W = nsdecls("w")
MAX_W_EMU = 5400000          # chiều rộng ảnh tối đa (≈ 15 cm, như hình trong phần 1–2)


class Report:
    def __init__(self, template):
        self.doc = docx.Document(template)
        self.body = self.doc.element.body
        self.sect = self.body[-1]                      # sectPr
        self._pic_id = 100

    # ------------------------------------------------------------ cơ bản
    def _add(self, el):
        self.sect.addprevious(el)
        return el

    @staticmethod
    def _runs(parts, size=None):
        """parts: str hoặc list gồm str / ('b', str) / ('i', str) / ('bi', str)."""
        if isinstance(parts, str):
            parts = [parts]
        out = []
        for p in parts:
            kind, text = ("n", p) if isinstance(p, str) else p
            rpr = ""
            if "b" in kind: rpr += "<w:b/><w:bCs/>"
            if "i" in kind: rpr += "<w:i/><w:iCs/>"
            if size: rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
            rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
            out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>')
        return "".join(out)

    def para(self, xml_ppr, parts, size=None):
        el = parse_xml(f"<w:p {W}><w:pPr>{xml_ppr}</w:pPr>{self._runs(parts, size)}</w:p>")
        return self._add(el)

    # ------------------------------------------------------------ tiêu đề
    def h1(self, text, page_break=True):
        pb = "<w:pageBreakBefore/>" if page_break else ""
        return self.para(f'<w:pStyle w:val="Heading1"/>{pb}<w:spacing w:after="300"/><w:jc w:val="center"/>', text)

    def h2(self, text):
        return self.para('<w:pStyle w:val="Heading2"/><w:keepNext/><w:spacing w:before="280" w:after="140"/>', text)

    def h3(self, text):
        return self.para('<w:pStyle w:val="Heading3"/><w:keepNext/><w:spacing w:before="200" w:after="100"/>', text)

    def h4(self, text):
        return self.para('<w:pStyle w:val="Heading4"/><w:keepNext/><w:spacing w:before="160" w:after="80"/>', text)

    # ------------------------------------------------------------ đoạn văn
    def p(self, parts, indent=True):
        fi = '<w:ind w:firstLine="567"/>' if indent else ""
        return self.para(f'<w:spacing w:after="120" w:line="360" w:lineRule="auto"/>{fi}<w:jc w:val="both"/>', parts)

    def bullet(self, parts, num_id=2):
        return self.para(f'<w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num_id}"/></w:numPr>'
                         '<w:spacing w:after="80" w:line="340" w:lineRule="auto"/><w:jc w:val="both"/>', parts)

    def formula(self, text):
        return self.para('<w:keepLines/><w:spacing w:before="60" w:after="120"/><w:jc w:val="center"/>', [("i", text)])

    def code(self, lines):
        """Khối lệnh SQL/mã: Courier New 10, nền xám nhạt."""
        for ln in lines:
            el = parse_xml(
                f'<w:p {W}><w:pPr><w:keepLines/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
                f'<w:spacing w:after="0" w:line="260" w:lineRule="auto"/><w:ind w:left="400"/></w:pPr>'
                f'<w:r><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr>'
                f'<w:t xml:space="preserve">{escape(ln)}</w:t></w:r></w:p>')
            self._add(el)
        self.para('<w:spacing w:after="120"/>', "")

    # ------------------------------------------------------------ chú thích
    def table_caption(self, num, text):
        return self.para('<w:keepNext/><w:spacing w:before="160" w:after="80"/><w:jc w:val="center"/>',
                         [("b", f"Bảng {num}. "), ("i", text)], size=23)

    def figure_caption(self, num, text):
        return self.para('<w:spacing w:after="200"/><w:jc w:val="center"/>', [("b", f"Hình {num}. "), ("i", text)], size=23)

    # ------------------------------------------------------------ bảng
    def table(self, header, rows, widths, align=None, bold_first_col=False, size=22, font=None, keep=None):
        """widths: tổng 9071 dxa. align: list 'l'/'c'/'r' cho từng cột (mặc định trái)."""
        n = len(header)
        align = align or ["l"] * n
        jc = {"l": "left", "c": "center", "r": "right"}
        mar = ('<w:tcMar><w:top w:w="50" w:type="dxa"/><w:left w:w="90" w:type="dxa"/>'
               '<w:bottom w:w="50" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tcMar>')
        fnt = f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>' if font else ""

        keep = (len(rows) <= 14) if keep is None else keep

        def cell(text, w, head=False, al="l", bold=False, kn=False):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9E2F3"/>' if head else ""
            b = "<w:b/><w:bCs/>" if (head or bold) else ""
            ppr = f'<w:pPr>{"<w:keepNext/>" if kn else ""}<w:jc w:val="{"center" if head else jc[al]}"/></w:pPr>'
            lines = str(text).split("\n")
            runs = "".join(
                f'<w:r><w:rPr>{fnt}{b}<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr>'
                f'{"<w:br/>" if k else ""}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>' for k, t in enumerate(lines))
            return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}{mar}</w:tcPr><w:p>{ppr}{runs}</w:p></w:tc>'

        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        bd = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
                     for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        tr = [f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{"".join(cell(h, w, True, kn=keep) for h, w in zip(header, widths))}</w:tr>']
        for ri, r in enumerate(rows):
            kn = keep and ri < len(rows) - 1
            tr.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>' +
                      "".join(cell(c, w, False, a, bold_first_col and k == 0, kn) for k, (c, w, a) in enumerate(zip(r, widths, align))) + "</w:tr>")
        xml = (f'<w:tbl {W}><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:tblBorders>{bd}</w:tblBorders>'
               '<w:tblCellMar><w:left w:w="10" w:type="dxa"/><w:right w:w="10" w:type="dxa"/></w:tblCellMar>'
               '<w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0"/>'
               f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(tr)}</w:tbl>')
        self._add(parse_xml(xml))
        self.para('<w:spacing w:after="120"/>', "")           # dòng trống sau bảng (như phần 1–2)

    # ------------------------------------------------------------ hình
    def figure(self, png_path, width_cm=14.8):
        from PIL import Image
        im = Image.open(png_path)
        w = min(int(width_cm * 360000), MAX_W_EMU)
        h = int(w * im.height / im.width)
        rid, _ = self.doc.part.get_or_add_image(str(png_path))
        self._pic_id += 1
        i = self._pic_id
        xml = (f'<w:p {W} xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
               'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
               'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
               'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
               '<w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr>'
               f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
               f'<wp:extent cx="{w}" cy="{h}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
               f'<wp:docPr id="{i}" name="Picture {i}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
               f'<pic:nvPicPr><pic:cNvPr id="{i}" name="{Path(png_path).name}"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
               '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
        self._add(parse_xml(xml))

    # ------------------------------------------------------------ mục lục (trường TOC, Word cập nhật khi mở)
    def toc(self):
        self.para('<w:spacing w:after="200"/><w:jc w:val="center"/>', [("b", "MỤC LỤC")], size=30)
        fld = (f'<w:p {W}><w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9071"/></w:tabs></w:pPr>'
               '<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
               '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r>'
               '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
               '<w:r><w:t>(Nhấn chuột phải vào đây → Update Field để cập nhật mục lục)</w:t></w:r>'
               '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
        self._add(parse_xml(fld))

    def save(self, path):
        self.doc.save(path)
