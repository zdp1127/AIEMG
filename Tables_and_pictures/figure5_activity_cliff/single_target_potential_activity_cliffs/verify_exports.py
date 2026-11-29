"""Verify exports with the bundled Python runtime; create lossless 600 dpi TIFF."""
from pathlib import Path
import csv,gzip,json,hashlib,sys
from PIL import Image
from pypdf import PdfReader
import pdfplumber

OUT=Path(__file__).resolve().parent; DATA=OUT/'data'; FIG=OUT/'figures'
quality=json.loads((DATA/'figure_quality.json').read_text())
images=[];pdfs=[]
for row in quality:
    png=FIG/(row['figure']+'.png');tif=FIG/(row['figure']+'.tiff')
    with Image.open(png) as im: im.convert('RGB').save(tif,compression='tiff_lzw',dpi=(600,600))
    for p in [png,tif]:
        with Image.open(p) as im:
            dpi=im.info['dpi'];assert all(abs(v-600)<.02 for v in dpi)
            assert list(im.size)==row['pixels'],(p.name,im.size,row['pixels'])
            images.append(dict(file=p.name,pixels=list(im.size),dpi=[float(v) for v in dpi]))
for p in sorted(list(FIG.glob('*.pdf'))+list(OUT.glob('*.pdf'))):
    reader=PdfReader(p);names=set()
    for page in reader.pages:
        for item in page['/Resources'].get('/Font',{}).get_object().values():
            font=item.get_object();name=str(font.get('/BaseFont'));names.add(name)
            assert 'TimesNewRoman' in name,(p.name,name)
            assert font.get('/Subtype')!='/Type3'
            for descendant in font.get('/DescendantFonts',[font]):
                desc=descendant.get_object()['/FontDescriptor'].get_object()
                assert '/FontFile2' in desc or '/FontFile3' in desc
    with pdfplumber.open(p) as doc:
        for page in doc.pages:
            for char in page.chars:
                assert -.5<=char['x0']<=char['x1']<=page.width+.5,(p.name,char)
                assert -.5<=char['top']<=char['bottom']<=page.height+.5,(p.name,char)
    pdfs.append(dict(file=p.name,pages=len(reader.pages),fonts=sorted(names),embedded=True,text_within_page=True))
sources=json.loads((DATA/'source_sha256.json').read_text())
for seed,files in sources.items():
    for name,sha in files.items():
        assert hashlib.sha256((OUT.parent/'AIEMG_allseed'/('AIEMG_seed'+seed)/name).read_bytes()).hexdigest()==sha
graphics_only='--graphics-only' in sys.argv
table_checks=json.loads((DATA/'export_verification.json').read_text())['table_checks'] if graphics_only else []
for row in ([] if graphics_only else csv.DictReader((DATA/'summary_by_seed.csv').open(encoding='utf-8-sig'))):
    seed=int(row['seed']);n=online=events=hi=0;keys=set()
    with gzip.open(DATA/('all_code_pairs_seed%d.csv.gz'%seed),'rt',encoding='utf-8-sig') as f:
        for pair in csv.DictReader(f):
            key=pair['pair_id'];assert key not in keys;keys.add(key)
            sim=float(pair['tanimoto']);diff=abs(float(pair['vina_a'])-float(pair['vina_b']))
            assert 0<sim<1 and diff>=.5-1e-12 and diff/(1-sim)>2
            assert abs(float(pair['abs_delta_vina'])-diff)<1e-10
            assert abs(float(pair['ACI'])-diff/(1-sim))<1e-10
            n+=1;online+=pair['observed_online']=='True';events+=int(pair['online_event_count']);hi+=sim>=.5
    assert n==int(row['posthoc_code_pairs']) and online==int(row['online_unique_pairs'])
    assert events==int(row['logged_pair_events']) and hi==int(row['posthoc_sim_ge_05'])
    table_checks.append(dict(seed=seed,n_pairs=n,online_unique_pairs=online,logged_events=events,all_pairs_meet_code_rule=True,unique_keys=True))
report=dict(images=images,pdfs=pdfs,table_checks=table_checks,source_files_unchanged=True,
            all_graphics_checks_passed=True,all_pair_table_checks_passed=True,pair_table_checks_reused=graphics_only)
(DATA/'export_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(raster_files=len(images),pdf_files=len(pdfs),dpi=600,all_graphics_checks_passed=True,all_pair_table_checks_passed=True)),flush=True)
