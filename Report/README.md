# Mẫu báo cáo LaTeX (SGU)

Mẫu báo cáo đồ án / môn học cho Khoa CNTT, Trường Đại học Sài Gòn: XeLaTeX + latexmk, tiếng Việt Unicode,
trang bìa và header có logo, mục lục, danh mục hình/bảng/đoạn mã, tài liệu tham khảo bằng biblatex.

Bản lưu trữ gốc: `/mnt/data/3_Resources/[Pattern]Report`. **Không viết báo cáo trực tiếp ở đây** — chép
sang project rồi làm trong bản chép.

Mẫu đang chứa sẵn một **tài liệu hướng dẫn 7 chương** (mỗi ví dụ gồm mã LaTeX + kết quả). Build một lần
và đọc PDF là cách nhanh nhất để biết mẫu làm được gì.

---

## 1. Bắt đầu nhanh

```bash
cp -r "/mnt/data/3_Resources/[Pattern]Report" <project>/report
cd <project>/report
latexmk                 # PDF ở build/main.pdf, và bản đặt tên theo \TenFilePDF cạnh main.tex
```

**Dùng VS Code:** VS Code chỉ đọc `.vscode/settings.json` ở **gốc thư mục đang mở**. Nếu mở cả
`<project>` (thường gặp) thì `report/.vscode/` bị bỏ qua — nút Build chạy recipe mặc định với
`-outdir=report/`, đè `out_dir` của latexmkrc và rải `.aux`, `main.pdf`… cạnh `main.tex`. Chép cấu hình
ra gốc project (đã có `<project>/.vscode/settings.json` thì trộn 4 khoá `latex-workshop.*` vào):

```bash
mkdir -p <project>/.vscode
cp -n <project>/report/.vscode/settings.json <project>/.vscode/settings.json
```

Các khoá dùng đường dẫn tương đối theo `main.tex` (`%DIR%`), nên chép nguyên văn là chạy.

Sau đó:

1. Sửa `config/metadata.tex` (mục 4).
2. Xoá các chương hướng dẫn trong `chapters/`, các phụ lục mẫu trong `appendices/` (giữ lại
   `b-bang-mau.tex` nếu cần bảng nhật ký / phân công), tạo chương của mình.
3. Sửa danh sách `\include{...}` trong `main.tex`.
4. Bỏ các trang đầu không cần (`\input{frontmatter/...}` trong `main.tex`).
5. Thay `references.bib` bằng tài liệu của đề tài.
6. Xoá `figures/vi-du-*.png`, `code/`, `scripts/ve_hinh_vi_du.py` khi không cần ví dụ nữa.

Cần cài trước: xem mục 2. Kiểm tra nhanh máy đã đủ chưa: `latexmk -v && xelatex -v && biber -v`.

## 2. Dependencies

Mẫu được tạo và kiểm tra trên **Fedora 44, TeX Live 2026**. Các hệ khác ghi theo tên gói tương ứng;
dòng nào đánh dấu *(chưa thử)* là chưa build thử trên máy thật.

### 2.1 Bắt buộc

| Thành phần | Vai trò | Phiên bản đã kiểm tra |
|---|---|---|
| **XeLaTeX** (TeX Live / MiKTeX) | Trình biên dịch: Unicode, font hệ thống, gõ tiếng Việt trực tiếp | XeTeX 3.141592653-2.6-0.999998 (TeX Live 2026) |
| **latexmk** | Tự chạy xelatex / biber đủ số lần; đọc `latexmkrc` | 4.88 |
| **Perl** | latexmk viết bằng Perl; đoạn chép PDF đặt tên trong `latexmkrc` cũng là Perl | 5.42 |
| **biber** | Xử lý `references.bib` cho biblatex (không dùng `bibtex`) | 2.22 — phải khớp phiên bản biblatex |
| **Các gói LaTeX** ở mục 2.2 | | TeX Live 2026 |

Font: **Times New Roman, Arial, Courier New** cho bản nộp. Thiếu thì mẫu tự dùng font dự phòng (mục 5),
nên font **không** phải điều kiện để build được.

### 2.2 Gói LaTeX mẫu sử dụng

Nạp trong `config/preamble.tex` (cột 1) và gói Fedora chứa nó (cột 3; tên gói TeX Live/CTAN thường trùng phần
sau `texlive-`).

| Gói LaTeX | Dùng cho | Gói Fedora |
|---|---|---|
| fontspec | Chọn font hệ thống | `texlive-fontspec` |
| babel + vietnamese | Ngắt từ, tên “Chương”, “Hình”, “Bảng”… tiếng Việt | `texlive-babel`, `texlive-babel-vietnamese` |
| amsmath, amsthm | Công thức nhiều dòng, định lý | `texlive-amsmath`, `texlive-amscls` |
| unicode-math + Latin Modern Math | Font toán OpenType | `texlive-unicode-math`, `texlive-lm-math` |
| geometry, fancyhdr | Lề trang, header / footer | `texlive-geometry`, `texlive-fancyhdr` |
| booktabs, array, tabularx, longtable | Bảng | `texlive-booktabs`, `texlive-tools` |
| colortbl | Tô màu hàng / ô bảng | `texlive-colortbl` |
| siunitx | Số, đơn vị, cột căn dấu thập phân | `texlive-siunitx` |
| graphicx, float, caption, subcaption | Ảnh, `[H]`, chú thích, hình con | `texlive-graphics`, `texlive-float`, `texlive-caption` |
| xcolor | Màu | `texlive-xcolor` |
| enumerate | Kiểu đánh số `a)`, `i.` | `texlive-tools` |
| mdframed (+ zref, needspace) | Hộp ghi chú, `\chuatrienkhai` | `texlive-mdframed`, `texlive-zref`, `texlive-needspace` |
| tikz (pgf) | Sơ đồ, đồ thị hàm số, trang nhận xét | `texlive-pgf` |
| listings | Mã nguồn | `texlive-listings` |
| algorithm, algorithmic | Mã giả | `texlive-algorithms` |
| biblatex | Tài liệu tham khảo | `texlive-biblatex` |
| hyperref | Liên kết, bookmark, metadata PDF | `texlive-hyperref` |
| Latin Modern | Font dự phòng cuối cùng | `texlive-lm` |

**Không dùng** (máy tạo mẫu chưa cài): `multirow`, `pgfplots`, `tcolorbox`, `wrapfig`, `enumitem`,
`csquotes`, `pdfpages`, `makecell`, `algpseudocode`, `algorithm2e`. Muốn dùng thì cài thêm (mục 2.4) rồi nạp
trong `preamble.tex`. biblatex sẽ cảnh báo thiếu `csquotes` — vô hại.

### 2.3 Font

| Font | Vai trò | Gói Fedora | Ubuntu / Debian *(chưa thử)* |
|---|---|---|---|
| Times New Roman, Arial, Courier New | Font chính (quy định trình bày) | `msttcore-fonts-installer` (RPM Fusion / tải về) | `ttf-mscorefonts-installer` |
| Liberation Serif / Sans / Mono | Dự phòng 1 — cùng kích thước Times / Arial / Courier | `liberation-serif-fonts`, `liberation-sans-fonts`, `liberation-mono-fonts` | `fonts-liberation` |
| TeX Gyre Termes / Heros / Cursor | Dự phòng 2 — có sẵn trên Overleaf | `texlive-tex-gyre` | `tex-gyre` |
| Latin Modern | Dự phòng cuối, luôn có cùng TeX | `texlive-lm` | `fonts-lmodern` |

Kiểm tra font có trên máy: `fc-list | grep -i "times new roman"`. Sau khi build, font thực sự được dùng in ở
`build/main.log`, dòng `Font chính:`.

### 2.4 Lệnh cài đặt

**Fedora** (đã kiểm tra):

```bash
sudo dnf install latexmk biber texlive-xetex \
  texlive-fontspec texlive-babel texlive-babel-vietnamese texlive-amsmath texlive-amscls \
  texlive-unicode-math texlive-lm texlive-lm-math texlive-geometry texlive-fancyhdr \
  texlive-booktabs texlive-tools texlive-colortbl texlive-siunitx texlive-graphics texlive-float \
  texlive-caption texlive-xcolor texlive-mdframed texlive-zref texlive-needspace texlive-pgf \
  texlive-listings texlive-algorithms texlive-biblatex texlive-hyperref \
  liberation-serif-fonts liberation-sans-fonts liberation-mono-fonts
# hoặc gọn hơn, cài dư: sudo dnf install texlive-scheme-medium texlive-babel-vietnamese latexmk biber
```

**Ubuntu / Debian** *(chưa thử)*:

```bash
sudo apt install texlive-xetex texlive-latex-extra texlive-science texlive-pictures \
  texlive-lang-other texlive-bibtex-extra biber latexmk fonts-lmodern fonts-liberation
# texlive-science: siunitx, algorithms · texlive-lang-other: babel-vietnamese
# texlive-bibtex-extra: biblatex · texlive-latex-extra: mdframed, zref, needspace…
```

**Windows** *(chưa thử)*: cài **MiKTeX** (bật *Install missing packages on-the-fly*) hoặc **TeX Live**.
MiKTeX cần thêm **Strawberry Perl** để chạy latexmk; TeX Live có sẵn Perl. Times New Roman có sẵn trên
Windows. Tên file PDF có dấu tiếng Việt chưa được thử trên Windows.

**macOS** *(chưa thử)*: cài **MacTeX** (đủ mọi gói, gồm latexmk, biber); Times New Roman có sẵn.

**Overleaf**: upload ZIP thư mục mẫu → Menu → Compiler: **XeLaTeX**. Gói đủ sẵn; không có Times New Roman
nên mẫu tự dùng TeX Gyre Termes.

Thiếu một gói khi build → log báo `File 'xxx.sty' not found`. Tìm gói chứa nó:
Fedora `dnf provides 'tex(xxx.sty)'`; TeX Live gốc `tlmgr search --global --file xxx.sty`.

### 2.5 Tuỳ chọn

| Công cụ | Dùng cho | Cài |
|---|---|---|
| VS Code + **LaTeX Workshop** (`james-yu.latex-workshop`) | Lưu là build, xem PDF trong tab, SyncTeX; cấu hình sẵn trong `.vscode/settings.json` | `code --install-extension james-yu.latex-workshop` |
| **LTeX+** (`ltex-plus.vscode-ltex-plus`) | Kiểm tra chính tả / ngữ pháp | Extension VS Code |
| Python 3 + matplotlib, numpy | Chạy `scripts/ve_hinh_vi_du.py` sinh ảnh ví dụ (đã thử: Python 3.14, matplotlib 3.11, numpy 2.5) | `pip install matplotlib numpy` |
| poppler-utils (`pdfinfo`, `pdftoppm`, `pdffonts`) | Đếm trang, xuất ảnh trang, xem font nhúng — dùng ở mục 10 | `dnf install poppler-utils` / `apt install poppler-utils` |
| ImageMagick (`montage`) | Ghép nhiều trang thành một ảnh để xem nhanh | `dnf install ImageMagick` / `apt install imagemagick` |
| git | Quản lý phiên bản báo cáo | |

## 3. Cấu trúc thư mục

```
report/
├── README.md              file này
├── main.tex               file gốc: thứ tự phần đầu, chương, phụ lục
├── latexmkrc              cấu hình build: xelatex, out_dir=build, chép PDF đặt tên
├── references.bib         tài liệu tham khảo
├── .gitignore             chặn build/, file trung gian, PDF ở thư mục gốc
├── .vscode/settings.json  LaTeX Workshop build bằng latexmkrc vào build/ (mở thư mục cha → chép ra gốc, mục 1)
├── config/
│   ├── metadata.tex       MỌI thông tin đề tài — sửa đầu tiên
│   ├── preamble.tex       gói, font (tự dự phòng), cỡ chữ, lề
│   └── macros.tex         lệnh riêng, header, kiểu listings, định lý, thuật toán
├── frontmatter/           cover, nhan-xet-gv, loi-cam-on, tu-viet-tat, loi-mo-dau
├── chapters/              mỗi chương một file (đang là 7 chương hướng dẫn)
├── appendices/            mỗi phụ lục một file
├── figures/               ảnh; \graphicspath đã trỏ vào đây
├── code/                  mã nguồn chèn bằng \lstinputlisting
└── scripts/               script sinh hình
```

Thứ tự trang: bìa → nhận xét GV → lời cảm ơn → mục lục → danh mục hình / bảng / đoạn mã → từ viết tắt
(số trang La Mã) → lời mở đầu → chương → tài liệu tham khảo → phụ lục.

## 4. Cấu hình — `config/metadata.tex`

| Lệnh | Ý nghĩa |
|---|---|
| `\TenTruong`, `\TenKhoa`, `\TenMonHoc`, `\TenDeTai` | Trang bìa, header, tiêu đề PDF |
| `\TenNhom`, `\DanhSachSV` | Trang bìa (mỗi dòng SV: `& Họ tên & MSSV \\`) |
| `\GVHD`, `\ThoiGian`, `\LoaiBaoCao` | Trang bìa, trang nhận xét |
| `\LinkRepo`, `\CommitNop` | Chân trang bìa |
| `\TenFilePDF` | Tên file PDF xuất cạnh `main.tex` (không đuôi; `{}` = không xuất). **Chỉ chữ thường**, không lệnh LaTeX — `latexmkrc` đọc dòng này bằng regex |
| `\BanNopfalse` / `\BanNoptrue` | Bản nháp / bản nộp (mục 6) |

## 5. Build

| Cách | Lệnh |
|---|---|
| Một lần | `latexmk` |
| Tự build khi lưu | `latexmk -pvc`, hoặc VS Code + LaTeX Workshop (lưu file là build) |
| Xoá file trung gian | `latexmk -c` |
| Build lại từ đầu | `rm -rf build && latexmk` |
| Build nhanh một chương | bỏ `%` ở dòng `\includeonly{...}` trong `main.tex` |

- PDF chính luôn là `build/main.pdf` (giữ tên `main` để VS Code xem và SyncTeX hoạt động). Sau mỗi lần
  chạy, `latexmkrc` chép nó thành `<\TenFilePDF>.pdf` cạnh `main.tex` nếu PDF mới hơn.
- **Font** tự chọn: Times New Roman → Liberation Serif → TeX Gyre Termes → Latin Modern. Font đã dùng in
  trong `build/main.log`, dòng `Font chính:`. Bản nộp nên build trên máy có Times New Roman.
- **Overleaf**: upload ZIP, Menu → Compiler: XeLaTeX. Phần chép PDF đặt tên trong `latexmkrc` chưa được thử trên Overleaf — tải PDF về rồi tự đổi tên.

## 6. Bản nháp và bản nộp

- `\BanNopfalse` (mặc định): dấu mờ “BẢN NHÁP” trên mọi trang; `\goiy{...}` hiện gợi ý xám,
  `\chualam{...}` hiện “(Chưa làm — …)”.
- `\BanNoptrue`: bỏ dấu mờ; **mỗi `\goiy` / `\chualam` còn sót là một lỗi build** chỉ đúng file:dòng
  (`Package baocao Error`). `\chuatrienkhai{...}` vẫn được phép — đó là khai báo trung thực phần chưa làm.

Lưu ý: tài liệu hướng dẫn có sẵn chứa `\goiy`/`\chualam` làm ví dụ, nên sẽ báo lỗi ở bản nộp cho tới khi
xoá các chương hướng dẫn.

## 7. Lệnh riêng của mẫu (`config/macros.tex`)

| Lệnh / môi trường | Dùng cho |
|---|---|
| `\goiy{...}` | Gợi ý nội dung cần viết khi dựng sườn bài |
| `\chualam{...}` | Ghi chú ngắn phần sẽ bổ sung |
| `\chuatrienkhai{...}` | Khung vàng “Chưa triển khai” |
| `\cmd{ten}` | In `\ten` trong bảng / chú thích (nơi `\verb` không dùng được) |
| `\logo{width=...}` | Logo khoa (tự bỏ qua nếu thiếu `figures/logoITSGU.png`) |
| `dinhnghia`, `dinhly`, `vidu`, `nhanxet`, `proof` | Định nghĩa / định lý / ví dụ (đánh số theo chương) |
| `algorithm` + `algorithmic` | Mã giả, từ khoá tiếng Việt, tên “Thuật toán N” |
| `lstlisting` (mặc định Python), `[style=latex]` | Mã nguồn; style `latex` để trình bày mã LaTeX |

Gói đã nạp: fontspec, babel (vietnamese), amsmath, amsthm, unicode-math, booktabs, tabularx, longtable,
colortbl, siunitx (dấu phẩy thập phân), graphicx, float, caption, subcaption, xcolor, mdframed, tikz,
listings, algorithm, algorithmic, biblatex (biber, numeric), hyperref.

## 8. Quy ước khi viết

- Mỗi chương một file `chapters/NN-ten-khong-dau.tex`, mở đầu bằng `\chapter{...}` + `\label{ch:...}`.
- Nhãn có tiền tố: `ch:`, `sec:`, `fig:`, `tab:`, `eq:`, `alg:`, `lst:`, `app:`. `\label` đặt **sau** `\caption`.
- Gọi hình / bảng bằng số: `Hình~\ref{fig:x}` (dấu `~` chống ngắt dòng).
- Hình dùng `[H]` (đặt đúng chỗ). Bảng dùng booktabs, không kẻ dọc.
- Mỗi câu một dòng trong mã nguồn → `git diff` gọn, dễ trộn khi làm nhóm.
- Số liệu, bảng lớn, biểu đồ sinh bằng script (giữ script trong repo), không gõ tay.
- Mọi nguồn (sách, bài báo, thư viện, trang web, công cụ AI) phải có trong `references.bib` và được `\cite`.

## 9. Lỗi đã gặp và cách tránh

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `IntCalcError:DivisionByZero` ở dòng `\section` | Có `$...$` trong tiêu đề → hỏng bookmark PDF. Gõ ký tự Unicode (×, ≤) hoặc `\texorpdfstring{$..$}{..}` |
| Chữ tiếng Việt / ký tự `├ │ └ ─` bị đảo trong `lstlisting` | listings chỉ xử lý mã ≤ 255. Đã sửa bằng danh sách `\lst@VNletters` trong `macros.tex` — ký tự mới bị đảo thì thêm mã Unicode của nó vào danh sách |
| `\verb` lỗi | Không dùng trong tiêu đề, `\caption`, ô `tabularx`. Dùng `\texttt{}` hoặc `\cmd{}` |
| `lstlisting` lồng `lstlisting` | Không được — đặt đoạn mã vào file trong `code/` rồi `\lstinputlisting` |
| `\newcommand{\o}` báo đã định nghĩa | Tên lệnh trùng lệnh có sẵn (`\o` = ø). Đổi tên |
| `\square` undefined | `unicode-math` không có; dùng `\fbox{...}` hoặc ký tự Unicode |
| Font shape `.../m/sc` undefined | Times New Roman không có chữ hoa nhỏ; `\textsc` rơi về chữ thường. Bỏ qua được |
| File `.aux`, `main.pdf` rải cạnh `main.tex` | LaTeX Workshop không đọc được `.vscode/settings.json` (thường do mở thư mục cha trong VS Code) nên chạy recipe mặc định có `-outdir`. latexmkrc đã tự bỏ `-outdir`/`-auxdir` nên file vẫn vào `build/`, nhưng trình xem PDF của VS Code sẽ không tìm thấy PDF. Chép cấu hình ra gốc thư mục đang mở (mục 1); vừa đổi nhánh / `git pull` làm `.vscode/` bị xoá rồi tạo lại thì chạy *Developer: Reload Window* |
| Thiếu gói `multirow`, `pgfplots`, `tcolorbox`, `wrapfig`, `enumitem`, `csquotes` | Chưa cài trên máy tạo mẫu; mẫu không dùng. Cần thì `tlmgr install <gói>` / `dnf install texlive-<gói>` |
| `latexmk` trả mã 12 nhưng có PDF | Chỉ là cảnh báo (overfull, font). Lỗi thật là dòng bắt đầu bằng `!` hoặc `file:dòng: ... Error` trong log |

## 10. Dành cho agent

Khi sửa báo cáo dùng mẫu này:

- **Chỉ sửa** `.tex`, `.bib`, `figures/`, `code/`, `scripts/`. Không sửa / commit `build/`, không xoá
  `\lst@VNletters` và khối `\chonfont` trong `config/`.
- Đổi thông tin đề tài → chỉ sửa `config/metadata.tex`, không hard-code ở chỗ khác.
- **Kiểm tra sau mỗi lần sửa** (đứng trong thư mục báo cáo):

  ```bash
  latexmk -silent main.tex >/dev/null 2>&1
  grep -nE '^!|^\./.*:[0-9]+: .*Error' build/main.log      # phải rỗng
  grep -E 'undefined' build/main.log | sort -u               # nhãn / trích dẫn sai
  grep -E 'Overfull \\hbox \(([0-9]{2,})' build/main.log     # tràn lề > 10pt nên sửa
  pdfinfo build/main.pdf | grep Pages
  ```

  Lần build đầu sau khi thêm trích dẫn có thể còn `undefined` — latexmk tự chạy lại; nếu vẫn còn, xem
  `build/main.blg`.
- Kiểm tra trực quan: `pdftoppm -r 50 -png -f N -l N build/main.pdf /tmp/x` rồi xem ảnh trang N.
  Ghép nhiều trang: `montage /tmp/x-*.png -tile 7x -geometry +3+3 sheet.png`.
- Không bịa số liệu: báo cáo chỉ ghi kết quả đã chạy thật; phần chưa có dùng `\chualam` hoặc
  `\chuatrienkhai`.
- Trước khi nộp: bật `\BanNoptrue`, build phải sạch lỗi.
