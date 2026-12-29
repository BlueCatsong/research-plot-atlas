"""Uniformly scale a one-page chart PDF to a physical width. Requires pypdf >= 5.
python paper_size.py pdf/zoom_dual_01.pdf myplot.pdf --mm 182
python paper_size.py pdf/density_fit_04.pdf single.pdf --mm 88.9
python paper_size.py matlab_vector.pdf submitted.pdf --mm 182 --pad-mm 3
This preserves vectors and scales type too. Inspect labels at the final print size.
"""
import argparse
import math
from pathlib import Path
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject

def scale_chart(source, target, mm=182, pad_mm=0):
    src, dest = Path(source), Path(target)
    if dest.suffix.lower() != '.pdf' or not (math.isfinite(mm) and mm > 0):
        raise ValueError('Choose a PDF name and a positive width in mm')
    if not (math.isfinite(pad_mm) and 0 <= pad_mm < mm/2):
        raise ValueError('Padding must be non-negative and smaller than half the page width')
    if dest.exists():
        raise FileExistsError('Use a new output file')
    reader = PdfReader(src)
    if len(reader.pages) != 1:
        raise ValueError('Expected a single figure page')
    # pypdf 7 requires a writer-owned page before editing the content stream.
    # Copy first so the transformation also works on pypdf 5 and 6.
    doc = PdfWriter()
    page = doc.add_page(reader.pages[0])
    if page.rotation:
        page.transfer_rotation_to_content()
    # Expand all page boxes around the vector content. This retains labels even when
    # MATLAB exports with a very tight page box. The stated width includes the margin.
    factor = (mm - 2 * pad_mm) * 72.0 / 25.4 / float(page.mediabox.width)
    page.scale_by(factor)
    if pad_mm:
        pad = pad_mm * 72.0 / 25.4
        box = page.mediabox
        page.add_transformation(Transformation().translate(tx=pad - float(box.left),
                                                           ty=pad - float(box.bottom)))
        edges = (0, 0, mm * 72 / 25.4, float(box.height) + pad * 2)
        for field in ('mediabox', 'cropbox', 'bleedbox', 'trimbox', 'artbox'):
            setattr(page, field, RectangleObject(edges))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as stream:
        doc.write(stream)
    return (float(page.mediabox.width)*25.4/72, float(page.mediabox.height)*25.4/72)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--mm', type=float, default=182)
    parser.add_argument('--pad-mm', type=float, default=0, help='Extra margin per edge within the final width (mm)')
    opt = parser.parse_args()
    w, h = scale_chart(opt.source, opt.target, opt.mm, opt.pad_mm)
    print(f'{w:.2f} x {h:.2f} mm  |  {opt.target}')
