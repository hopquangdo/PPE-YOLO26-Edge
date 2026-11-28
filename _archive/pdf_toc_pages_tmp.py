import os
import tempfile

import pymupdf


path = r"D:\Workspace\Research\ultralytics\DATN\Báo cáo\.output\Chuong_6_Bo_Hinh_6_1_Muc_6_8.pdf"
regular_font = r"C:\Windows\Fonts\times.ttf"
bold_font = r"C:\Windows\Fonts\timesbd.ttf"
entries = [
    (0, "CHƯƠNG 6. TRIỂN KHAI ỨNG DỤNG", 99),
    (0, "6.1  Triển khai suy luận đa luồng trên thiết bị biên", 100),
    (0, "6.2  Chức năng và luồng nghiệp vụ", 101),
    (1, "6.2.1  Tác nhân", 101),
    (1, "6.2.2  Ca sử dụng", 102),
    (0, "6.3  Đường truyền sự kiện từ thiết bị biên", 104),
    (0, "6.4  Dữ liệu, giao diện lập trình và phân quyền", 105),
    (1, "6.4.1  Cơ sở dữ liệu", 105),
    (1, "6.4.2  Giao diện lập trình và phân quyền", 106),
    (0, "6.5  Giao diện", 107),
    (0, "6.6  Luật vi phạm và tham số vận hành trên thiết bị biên", 107),
    (0, "6.7  Tóm tắt chương", 112),
]

doc = pymupdf.open(path)
doc.delete_page(0)
page = doc.new_page(pno=0, width=595.28, height=841.89)
regular_metrics = pymupdf.Font(fontfile=regular_font)
bold_metrics = pymupdf.Font(fontfile=bold_font)
page.insert_font(fontname="TNR", fontfile=regular_font)
page.insert_font(fontname="TNRB", fontfile=bold_font)

title = "MỤC LỤC"
page.insert_text(
    ((595.28 - bold_metrics.text_length(title, 18)) / 2, 78),
    title,
    fontsize=18,
    fontname="TNRB",
    fontfile=bold_font,
    color=(0, 0, 0),
)

y = 132
for depth, label, page_number in entries:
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
    page.insert_text(
        (x, y),
        label,
        fontsize=size,
        fontname=fontname,
        fontfile=bold_font if is_chapter else regular_font,
        color=(0, 0, 0),
    )
    page.insert_text(
        (x + label_width + 5, y),
        "." * dot_count,
        fontsize=size,
        fontname="TNR",
        fontfile=regular_font,
        color=(0, 0, 0),
    )
    page.insert_text(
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
        *[
            [2 if depth == 0 else 3, label, destination]
            for (depth, label, _), destination in zip(
                entries[1:], [3, 4, 4, 5, 7, 8, 8, 9, 10, 10, 13]
            )
        ],
    ]
)
fd, temp_path = tempfile.mkstemp(
    prefix="ch6_toc_pages_", suffix=".pdf", dir=os.path.dirname(path)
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
toc_text = result[0].get_text().replace("\u00a0", " ")
if "6.1" not in toc_text or "100" not in toc_text or "112" not in toc_text:
    raise RuntimeError("The contents page page-number check failed.")
if len(result) != 13:
    raise RuntimeError(f"Expected 13 pages; found {len(result)}")
print("pages:", len(result))
print("updated contents page:", toc_text)
result.close()
