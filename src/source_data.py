"""Deterministic, aggregate-only figure source tables.

Each panel records the actual values passed to its artists. The XML writer
accepts only scalars, so a study record or frame cannot be exported by passing
it through as an unexamined object. No workbook formulas or external links.
"""
from collections import OrderedDict
from pathlib import Path
from math import isfinite, isnan
from numbers import Integral, Real
from datetime import datetime
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SHEETS = tuple(f'Figure_{i}' for i in range(1, 6)) + tuple(f'Extended_Data_Fig_{i}' for i in range(1, 5))
PANELS = ('abc', 'abcd', 'abcd', 'ab', 'abcd', 'a', 'ab', 'abc', 'ab')
HEADERS = OrderedDict(
    panel='Panel', measure='Measure', group='Group', level='Level', unit='Unit',
    wave='Relative wave k', years='Years', x='X', y='Y', estimate='Estimate',
    low='95% CI lower', high='95% CI upper', p='P value', joint_p='Joint P',
    n='Participants', events='Events', pairs='Pairs', visits='Visits', n_exp='Exposed',
    n_ctl='Controls', observed_n='Observed', countries='Countries', i2='I² (%)',
    q_p='Heterogeneity P', longitude='Longitude (°)', latitude='Latitude (°)',
    count='Count', denom='Denominator', design_pairs='Design pairs')
_COUNTS = {'n','events','pairs','visits','n_exp','n_ctl','observed_n','countries','count','denom','wave','design_pairs'}
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OFF = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT = "application/vnd.openxmlformats-officedocument.spreadsheetml."
_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


def record(ax, panel, measure, group=None, unit=None, **values):
    """Record a single aggregate point, contrast, test or support count."""
    row = dict(panel=panel, measure=measure, group=group, unit=unit, **values)
    if set(row) - HEADERS.keys():
        raise KeyError(set(row) - HEADERS.keys())
    if not hasattr(ax.figure, 'aggregate_points'):
        ax.figure.aggregate_points = []
    clean = {}
    for field, val in row.items():
        if val is None or (isinstance(val, Real) and isnan(val)):
            continue
        if isinstance(val, str):
            val = val.replace('\n', ' ').strip()
            if not val:
                continue
            if field in ('p', 'q_p', 'joint_p') and not val.startswith(('<','>')):
                val = float(val)
        if isinstance(val, Real):
            assert isfinite(val), (field, val)
            if field in _COUNTS:
                assert int(val) == val
            if field in ('p','q_p','joint_p'):
                assert 0 <= val <= 1
            val = int(val) if isinstance(val, Integral) or field in _COUNTS else float(val)
        elif not isinstance(val, str) or len(val) > 100:
            raise ValueError(f'Invalid aggregate field {field}')
        clean[field] = val
    if 'low' in clean and 'high' in clean:
        assert clean['low'] <= clean['estimate'] <= clean['high'], clean
    ax.figure.aggregate_points.append(clean)


def effect(ax, panel, measure, group, row, unit='SD', *, ratio=False, **kw):
    """Capture a regression contrast with its analysis sample and uncertainty."""
    keys = ('ratio','ratio_low','ratio_high') if ratio else ('beta','ci_low','ci_high')
    record(ax,panel,measure,group,'HR' if ratio else unit,
           estimate=row[keys[0]],low=row[keys[1]],high=row[keys[2]],p=row.p_value,
           n=row.n_people,pairs=row.n_pairs,events=getattr(row,'n_events',None),
           visits=None if ratio else row.n_obs,**kw)


def _styles():
    body = '<sz val="10"/><name val="Arial"/>'
    fonts = f'<fonts count="2"><font>{body}<color rgb="FF192C3D"/></font><font>{body}<b/><color rgb="FFFFFFFF"/></font></fonts>'
    fills = ('<fills count="5"><fill><patternFill patternType="none"/></fill>'
             '<fill><patternFill patternType="gray125"/></fill>' +
             ''.join(f'<fill><patternFill patternType="solid"><fgColor rgb="FF{c}"/><bgColor indexed="64"/></patternFill></fill>'
                     for c in ('1F4E78','F0F5F9','FFFFFF')) + '</fills>')
    def fmt(font,fill,num,align):
        return (f'<xf numFmtId="{num}" fontId="{font}" fillId="{fill}" borderId="0" xfId="0" '
                'applyFont="1" applyFill="1" applyNumberFormat="1" applyAlignment="1">'
                f'<alignment horizontal="{align}" vertical="center"/></xf>')
    formats = [fmt(0,0,0,'left'),fmt(1,2,0,'center')]
    for fill in (3,4):
        for num,align in ((0,'left'),(3,'right'),(164,'right'),(165,'right')):
            formats.append(fmt(0,fill,num,align))
    return (f'<styleSheet xmlns="{_MAIN}"><numFmts count="2">'
            '<numFmt numFmtId="164" formatCode="0.000000"/>'
            '<numFmt numFmtId="165" formatCode="0.0000E+00"/></numFmts>' + fonts + fills +
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            f'<cellXfs count="{len(formats)}">' + ''.join(formats) + '</cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


def _worksheet(rows, share):
    fields = [k for k in HEADERS if any(k in row for row in rows)]
    assert 1 <= len(fields) <= 26
    span = f'A1:{chr(64+len(fields))}{len(rows)+1}'
    out = [f'<worksheet xmlns="{_MAIN}"><dimension ref="{span}"/>',
           '<sheetViews><sheetView workbookViewId="0" showGridLines="0" zoomScale="90">'
           '<pane xSplit="2" ySplit="1" topLeftCell="C2" activePane="bottomRight" state="frozen"/>'
           '<selection pane="topRight" activeCell="C1" sqref="C1"/>'
           '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
           '<selection pane="bottomRight" activeCell="C2" sqref="C2"/>'
           '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="16"/><cols>']
    for j,k in enumerate(fields,1):
        longest = max((len(row[k]) for row in rows if isinstance(row.get(k),str)), default=0)
        width = max(10 if k=='panel' else 15, len(HEADERS[k])+6, round(longest*1.12)+4)
        out.append(f'<col min="{j}" max="{j}" width="{width}" customWidth="1"/>')
    out.append('</cols><sheetData>')
    # Stable sort groups each chart panel while retaining plotting order within it.
    for i,row in enumerate([HEADERS]+sorted(rows,key=lambda v:v["panel"]),1):
        out.append('<row r="1" ht="22" customHeight="1">' if i==1 else f'<row r="{i}">')
        for j,k in enumerate(fields):
            if k not in row:
                continue
            val = row[k]
            cell_type = 'n'
            style = 2 + 4*(i%2)
            if isinstance(val,str):
                cell_type = 's'
                val = share(val)
            elif k in _COUNTS:
                style += 1
            elif val and abs(val)<.0001:
                style += 3
            else:
                style += 2
            address = chr(65+j)+str(i)
            out.append(f'<c r="{address}" t="{cell_type}" s="{1 if i==1 else style}"><v>{val}</v></c>')
        out.append('</row>')
    out.append(f'</sheetData><autoFilter ref="{span}"/></worksheet>')
    return ''.join(out)


def write_source_data(tables=None, path=None):
    """Build nine sheets in publication order, with fixed ZIP metadata."""
    if tables is None:
        from generate_nature_figures import figures
        from plot_style import plt
        tables = {}
        for name,func in figures():
            fig = func()
            tables[name] = fig.aggregate_points
            plt.close(fig)
    assert tuple(tables) == SHEETS
    path = path or ROOT/'deliverables'/'Source_Data.xlsx'
    path.parent.mkdir(parents=True, exist_ok=True)
    strings = {}
    total = 0
    def share(value):
        nonlocal total
        total += 1
        return strings.setdefault(value, len(strings))
    def rel(i,kind,target):
        return f'<Relationship Id="rId{i}" Type="{kind}" Target="{target}"/>'
    def override(name,ctype):
        return f'<Override PartName="/{name}" ContentType="{ctype}"/>'
    sheets,links = [],[]
    types = ['<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
             '<Default Extension="xml" ContentType="application/xml"/>',
             override('docProps/core.xml','application/vnd.openxmlformats-package.core-properties+xml'),
             override('xl/workbook.xml',_CT+'sheet.main+xml')]
    stamp = datetime.now().timetuple()[:6]
    with ZipFile(path,'w') as z:
        def part(name,body):
            entry = ZipInfo(name,date_time=stamp)
            z.writestr(entry,(_XML+body).encode('utf-8'),compress_type=ZIP_DEFLATED,compresslevel=9)
        part('docProps/core.xml','<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:creator/><cp:lastModifiedBy/></cp:coreProperties>')
        part('_rels/.rels',f'<Relationships xmlns="{_PKG}">'+rel(1,_OFF+'/officeDocument','xl/workbook.xml')+
             rel(2,_PKG+'/metadata/core-properties','docProps/core.xml')+'</Relationships>')
        for i,(name,panels) in enumerate(zip(SHEETS,PANELS),1):
            rows = tables[name]
            assert set(r['panel'] for r in rows)==set(panels), name
            filename = f'worksheets/sheet{i}.xml'
            sheets.append(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>')
            links.append(rel(i,_OFF+'/worksheet',filename))
            types.append(override('xl/'+filename,_CT+'worksheet+xml'))
            part('xl/'+filename,_worksheet(rows,share))
        for kind in ('styles','sharedStrings'):
            links.append(rel(len(links)+1,_OFF+'/'+kind,kind+'.xml'))
            types.append(override('xl/'+kind+'.xml',_CT+kind+'+xml'))
        part('xl/workbook.xml',f'<workbook xmlns="{_MAIN}" xmlns:r="{_OFF}"><bookViews><workbookView activeTab="0"/></bookViews><sheets>'+''.join(sheets)+'</sheets></workbook>')
        part('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{_PKG}">'+''.join(links)+'</Relationships>')
        part('xl/styles.xml',_styles())
        part('xl/sharedStrings.xml',f'<sst xmlns="{_MAIN}" count="{total}" uniqueCount="{len(strings)}">'+
             ''.join(f'<si><t>{escape(s)}</t></si>' for s in strings)+'</sst>')
        part('[Content_Types].xml',''.join(types)+'</Types>')
    print('Source Data', {key:len(v) for key,v in tables.items()}, flush=True)
    return path


if __name__=='__main__':
    write_source_data()
