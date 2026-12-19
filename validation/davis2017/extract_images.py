"""Page text, embedded images and cropped figure panels of the source PDFs.

Requires PyMuPDF (fitz) and Pillow.

Reads davis2015_thesis.pdf, davis2017_AM.pdf and img/els_gr{4,7,8}_lrg.jpg
in validation/davis2017.
Writes davis2015_thesis.txt, davis2017_AM.txt, img/thesis_p*.png,
img/AM_p*.png and img/els_gr*_crop.png there.

Run:  cd validation/davis2017 && python extract_images.py
"""
import fitz
from PIL import Image

t = fitz.open('davis2015_thesis.pdf')
open('davis2015_thesis.txt', 'w').write('\n'.join('=== PDFPAGE %d ===\n' % (i + 1) + p.get_text() for i, p in enumerate(t)))
for pno in list(range(100, 104)) + list(range(110, 128)):
    for k, im in enumerate(t[pno].get_images(full=True)):
        pix = fitz.Pixmap(t, im[0])
        if pix.n - pix.alpha >= 4:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save('img/thesis_p%03d_%d.png' % (pno + 1, k))
a = fitz.open('davis2017_AM.pdf')
open('davis2017_AM.txt', 'w').write('\n'.join('=== PAGE %d ===\n' % (i + 1) + p.get_text() for i, p in enumerate(a)))
for pno in range(16, 20):
    for k, im in enumerate(a[pno].get_images(full=True)):
        pix = fitz.Pixmap(a, im[0])
        if pix.n - pix.alpha >= 4:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save('img/AM_p%02d_%d.png' % (pno + 1, k))
im = Image.open('img/els_gr7_lrg.jpg'); im.crop((0, 1040, 1665, 2258)).save('img/els_gr7b_crop.png')
im = Image.open('img/els_gr8_lrg.jpg'); im.crop((0, 0, 1657, 1150)).save('img/els_gr8a_crop.png'); im.crop((0, 1190, 1657, 2307)).save('img/els_gr8b_crop.png')
im = Image.open('img/els_gr4_lrg.jpg'); im.crop((0, 0, 1654, 1235)).save('img/els_gr4a_crop.png'); im.crop((0, 1245, 1654, 2470)).save('img/els_gr4b_crop.png')
print('done')
