"""Verify delivered scientific figures and preserve the original data."""
from pathlib import Path
import json,hashlib,csv,gzip
from PIL import Image
from pypdf import PdfReader
import pdfplumber

OUT=Path(__file__).resolve().parent;DATA=OUT/'data';FIG=OUT/'figures'
quality=json.loads((DATA/'figure_quality.json').read_text())
images=[];pdfs=[]
for row in quality:
    png=FIG/(row['figure']+'.png');tiff=FIG/(row['figure']+'.tiff')
    with Image.open(png) as im:im.convert('RGB').save(tiff,compression='tiff_lzw',dpi=(600,600))
    for path in [png,tiff]:
        with Image.open(path) as im:
            dpi=im.info['dpi'];assert all(abs(x-600)<.02 for x in dpi)
            assert list(im.size)==row['pixels']
            images.append(dict(file=path.name,pixels=list(im.size),dpi=[float(x) for x in dpi]))
for path in sorted(list(FIG.glob('*.pdf'))+list(OUT.glob('*.pdf'))):
    reader=PdfReader(path);font_names=set()
    for page in reader.pages:
        for font in page['/Resources'].get('/Font',{}).get_object().values():
            font=font.get_object();name=str(font.get('/BaseFont'));font_names.add(name)
            assert 'TimesNewRoman' in name and font.get('/Subtype')!='/Type3'
            for descendant in font.get('/DescendantFonts',[font]):
                descriptor=descendant.get_object()['/FontDescriptor'].get_object()
                assert '/FontFile2' in descriptor or '/FontFile3' in descriptor
    with pdfplumber.open(path) as doc:
        for page in doc.pages:
            for char in page.chars:
                assert -.5<=char['x0']<=char['x1']<=page.width+.5,(path.name,char)
                assert -.5<=char['top']<=char['bottom']<=page.height+.5,(path.name,char)
    pdfs.append(dict(file=path.name,pages=len(reader.pages),fonts=sorted(font_names),all_fonts_embedded=True,text_within_page=True))
source=json.loads((DATA/'source_sha256.json').read_text())
for seed,files in source.items():
    for name,sha in files.items():
        assert hashlib.sha256((OUT.parent/'AIEMG_allseed'/('AIEMG_seed'+seed)/name).read_bytes()).hexdigest()==sha
ref=json.loads((DATA/'reference_audit.json').read_text(encoding='utf-8'))
assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
model=json.loads((DATA/'projection_metadata.json').read_text())
with gzip.open(DATA/'zinc_coordinates.csv.gz','rt',encoding='utf-8-sig') as f:
    count=sum(1 for row in csv.DictReader(f))
assert count==model['n_zinc']
with (DATA/'aiemg_coordinates.csv').open(encoding='utf-8-sig') as f:
    gen=list(csv.DictReader(f))
assert len(gen)==model['n_aiemg'] and len({r['smiles'] for r in gen})==len(gen)
assert all(0<=float(r['nearest_zinc_tanimoto'])<=1 for r in gen)
report=dict(images=images,pdfs=pdfs,source_files_unchanged=True,all_molecules_exported=True,all_graphics_checks_passed=True)
(DATA/'export_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(png_tiff_files=len(images),pdf_files=len(pdfs),dpi=600,fonts='Times New Roman',all_checks_passed=True)),flush=True)
