import os
import tempfile

import pymupdf


path = r"D:\Workspace\Research\ultralytics\DATN\Báo cáo\.output\Chuong_6_Bo_Hinh_6_1_Muc_6_8.pdf"
regular_font = r"C:\Windows\Fonts\times.ttf"
bold_font = r"C:\Windows\Fonts\timesbd.ttf"
renumber = {
    "6.2": "6.1",
    "6.3": "6.2",
    "6.3.1": "6.2.1",
    "6.3.2": "6.2.2",
    "6.4": "6.3",
    "6.5": "6.4",
    "6.5.1": "6.4.1",
    "6.5.2": "6.4.2",
    "6.6": "6.5",
    "6.7": "6.6",
    "6.9": "6.7",
}

doc = pymupdf.open(path)
replacements = {}
found = {number: 0 for number in renumber}
reference_count = 0

for page_number, page in enumerate(doc):
    for block in page.get_text("dict")["blocks"]:
        if "lines" not in block:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                old_number = span["text"].strip()
                if (
                    old_number in renumber
                    and "BoldMT" in span["font"]
                    and span["size"] >= 12
                ):
                    bounds = pymupdf.Rect(span["bbox"])
                    page.add_redact_annot(
                        pymupdf.Rect(
                            bounds.x0 - 0.15,
                            bounds.y0 - 0.15,
                            bounds.x1 + 0.15,
                            bounds.y1 + 0.15,
                        ),
                        fill=(1, 1, 1),
                    )
                    replacements.setdefault(page_number, []).append(
                        (span["origin"], renumber[old_number], span["size"], True)
                    )
                    found[old_number] += 1

                if "Mục 6.7" in span["text"]:
                    for bounds in page.search_for("Mục 6.7"):
                        page.add_redact_annot(
                            pymupdf.Rect(
                                bounds.x0 - 0.15,
                                bounds.y0 - 0.15,
                                bounds.x1 + 0.15,
                                bounds.y1 + 0.15,
                            ),
                            fill=(1, 1, 1),
                        )
                        replacements.setdefault(page_number, []).append(
                            (
                                (bounds.x0, span["origin"][1]),
                                "Mục 6.6",
                                span["size"],
                                False,
                            )
                        )
                        reference_count += 1

if any(count != 1 for count in found.values()):
    doc.close()
    raise RuntimeError(f"Unexpected section heading counts: {found}")
if reference_count != 1:
    doc.close()
    raise RuntimeError(f"Unexpected internal reference count: {reference_count}")

for page_number, items in replacements.items():
    page = doc[page_number]
    page.apply_redactions(images=0, graphics=0, text=0)
    for origin, text, size, is_bold in items:
        page.insert_text(
            origin,
            text,
            fontsize=size,
            fontname="TNRB" if is_bold else "TNR",
            fontfile=bold_font if is_bold else regular_font,
            color=(0, 0, 0),
            overlay=True,
        )

toc_entries = [
    (0, "CHƯƠNG 6. TRIỂN KHAI ỨNG DỤNG", 2),
    (0, "6.1  Triển khai suy luận đa luồng trên thiết bị biên", 3),
    (0, "6.2  Chức năng và luồng nghiệp vụ", 4),
    (1, "6.2.1  Tác nhân", 4),
    (1, "6.2.2  Ca sử dụng", 5),
    (0, "6.3  Đường truyền sự kiện từ thiết bị biên", 7),
    (0, "6.4  Dữ liệu, giao diện lập trình và phân quyền", 8),
    (1, "6.4.1  Cơ sở dữ liệu", 8),
    (1, "6.4.2  Giao diện lập trình và phân quyền", 9),
    (0, "6.5  Giao diện", 10),
    (0, "6.6  Luật vi phạm và tham số vận hành trên thiết bị biên", 10),
    (0, "6.7  Tóm tắt chương", 13),
]

toc_page = doc.new_page(pno=0, width=595.28, height=841.89)
regular_metrics = pymupdf.Font(fontfile=regular_font)
bold_metrics = pymupdf.Font(fontfile=bold_font)
toc_page.insert_font(fontname="TNR", fontfile=regular_font)
toc_page.insert_font(fontname="TNRB", fontfile=bold_font)
title = "MỤC LỤC"
toc_page.insert_text(
    ((595.28 - bold_metrics.text_length(title, 18)) / 2, 78),
    title,
    fontsize=18,
    fontname="TNRB",
    fontfile=bold_font,
    color=(0, 0, 0),
)

y = 132
for depth, label, page_number in toc_entries:
    is_chapter = depth == 0 and label.startswith("CHƯƠNG")
    size = 12 if is_chapter else (11.2 if depth == 0 else 10.8)
    metrics = bold_metrics if is_chapter else regular_metrics
    fontname = "TNRB" if is_chapter else "TNR"
    x = 85 + depth * 18
    label_width = metrics.text_length(label, size)
    page_label = str(page_number)
    page_width = regular_metrics.text_length(page_label, size)
    dot_width = regular_metrics.text_length(".", size)
    dot_count = max(2, int((510 - page_width - x - label_width - 8) / dot_width))
    toc_page.insert_text(
        (x, y),
        label,
        fontsize=size,
        fontname=fontname,
        fontfile=bold_font if is_chapter else regular_font,
        color=(0, 0, 0),
    )
    toc_page.insert_text(
        (x + label_width + 5, y),
        "." * dot_count,
        fontsize=size,
        fontname="TNR",
        fontfile=regular_font,
        color=(0, 0, 0),
    )
    toc_page.insert_text(
        (510 - page_width, y),
        page_label,
        fontsize=size,
        fontname="TNR",
        fontfile=regular_font,
        color=(0, 0, 0),
    )
    y += 29 if is_chapter else 27

doc.set_toc(
    [
        [1, "Mục lục", 1],
        [1, "Chương 6. Triển khai ứng dụng", 2],
        *[[2 if depth == 0 else 3, label, page] for depth, label, page in toc_entries[1:]],
    ]
)
doc.set_metadata({"title": "Chương 6 - Mục lục đã cập nhật"})

fd, temp_path = tempfile.mkstemp(
    prefix="ch6_toc_", suffix=".pdf", dir=os.path.dirname(path)
)
os.close(fd)
try:
    doc.save(temp_path, garbage=4, deflate=True)
    doc.close()
    os.replace(temp_path, path)
except Exception:
    doc.close()
    if os.path.exists(temp_path):
        os.remove(temp_path)
    raise

result = pymupdf.open(path)
texts = [page.get_text() for page in result]
if len(result) != 13:
    raise RuntimeError(f"Expected 13 pages; found {len(result)}")
if "MỤC LỤC" not in texts[0]:
    raise RuntimeError("The contents page was not generated.")
if "6.7\nTóm tắt chương" not in texts[-1]:
    raise RuntimeError("The chapter summary was not renumbered.")
if "6.9\nTóm tắt chương" in texts[-1]:
    raise RuntimeError("The old summary number remains.")
if "Mục 6.6" not in texts[3]:
    raise RuntimeError("The internal section reference was not updated.")

print("pages:", len(result), "bytes:", os.path.getsize(path))
print("headings renumbered:", found)
print("contents page:", texts[0])
print("first section page:", texts[2][:100].replace("\n", " | "))
print("summary heading:", texts[-1].splitlines()[:2])
result.close()
