import fitz  # PyMuPDF
from pathlib import Path
import argparse


def render_pdf(pdf_path: Path, out_dir: Path, dpi: int = 250, flatten: bool = False, first_page_only: bool = False):
    """渲染单个 PDF 为图片；默认每个 PDF 一个子目录，避免重名冲突。"""
    doc = fitz.open(pdf_path.as_posix())
    target_dir = out_dir if flatten else out_dir / pdf_path.stem
    target_dir.mkdir(parents=True, exist_ok=True)

    page_indices = [0] if first_page_only else range(len(doc))
    for i in page_indices:
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        name = f"{pdf_path.stem}_page_{i:03d}.png" if flatten else f"page_{i:03d}.png"
        pix.save((target_dir / name).as_posix())


def render_path(
    input_path: Path,
    out_dir: Path,
    dpi: int = 250,
    flatten: bool = False,
    skip_substr: str | None = None,
    delete_matched: bool = False,
    first_page_substr: str | None = None,
    first_page_suffix: str | None = None,
    first_page_except_substr: str | None = None,
):
    """输入文件或目录；目录下递归渲染所有 .pdf。支持按子串过滤/删除，和“只取第一页”规则。"""
    def matched(p: Path) -> bool:
        return skip_substr and skip_substr in p.name
    def first_page_only(p: Path) -> bool:
        stem = p.stem
        cond_substr = first_page_substr and first_page_substr in stem
        cond_suffix = first_page_suffix and stem.endswith(first_page_suffix)
        cond_except = first_page_except_substr and first_page_except_substr in stem
        return (cond_substr or cond_suffix) and not cond_except

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {input_path}")
        if matched(input_path):
            if delete_matched:
                input_path.unlink(missing_ok=True)
            return
        render_pdf(input_path, out_dir, dpi=dpi, flatten=flatten, first_page_only=first_page_only(input_path))
        return

    pdfs = sorted(p for p in input_path.rglob("*.pdf") if p.is_file())
    if not pdfs:
        raise FileNotFoundError(f"No pdf files found under {input_path}")

    for pdf in pdfs:
        if matched(pdf):
            if delete_matched:
                pdf.unlink(missing_ok=True)
            continue
        render_pdf(pdf, out_dir, dpi=dpi, flatten=flatten, first_page_only=first_page_only(pdf))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将单个 PDF 或目录下所有 PDF 渲染为图片。")
    parser.add_argument("input", type=Path, help="PDF 文件或包含 PDF 的目录")
    parser.add_argument("out_dir", type=Path, help="输出目录")
    parser.add_argument("--dpi", type=int, default=250, help="渲染 DPI，越大越清晰但文件更大")
    parser.add_argument(
        "--flatten",
        action="store_true",
        help="输出不建子目录，全部放在 out_dir（可能发生重名时会覆盖）",
    )
    parser.add_argument(
        "--skip-substr",
        default="目录",
        help="文件名含此子串则跳过（默认：目录）；设为空字符串则不过滤",
    )
    parser.add_argument(
        "--delete-matched",
        action="store_true",
        help="若匹配 --skip-substr 则直接删除源 PDF",
    )
    parser.add_argument(
        "--first-page-substr",
        default="说明书",
        help="文件名含此子串则只渲染第一页（默认：说明书）",
    )
    parser.add_argument(
        "--first-page-suffix",
        default="表",
        help="文件名（去扩展名）以该后缀结尾则只渲染第一页（默认：表）",
    )
    parser.add_argument(
        "--first-page-except-substr",
        default="仪表",
        help="若文件名含此子串则不应用只取第一页规则（默认：仪表）",
    )
    args = parser.parse_args()
    skip_val = args.skip_substr if args.skip_substr else None
    render_path(
        args.input,
        args.out_dir,
        dpi=args.dpi,
        flatten=args.flatten,
        skip_substr=skip_val,
        delete_matched=args.delete_matched,
        first_page_substr=args.first_page_substr if args.first_page_substr else None,
        first_page_suffix=args.first_page_suffix if args.first_page_suffix else None,
        first_page_except_substr=args.first_page_except_substr if args.first_page_except_substr else None,
    )
