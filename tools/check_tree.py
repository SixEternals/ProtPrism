"""Read-only review of the index. Run from the main checkout before publishing."""
import ast
import re
import subprocess
from pathlib import Path

def git(*args):
    return subprocess.check_output(['git', *args])

assert Path('README.md').is_file()
allowed = re.compile(r'(?:README\.md|\.gitignore|\.gitattributes|assets/(?:protprism|displacement)\.svg|(?:tools|tests)/[\w.-]+\.py|InputAtlas/(?:v8/base\.py|v12/common\.py|v13/(?:[\w.-]+\.py|math/bounds_(?:verify\.py|pairs\.csv|groups\.csv))))')
sensitive = re.compile(rb'(?i)(?:/data/[^/]+/code[0-9]/|/h[o]me/|/r[o]ot/|100\.66\.|-----BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|(?:password|secret|api_key|access_token)\s*=\s*["\x27])')
entries = git('ls-files','--stage','-z').decode().strip('\0').split('\0')
for item in entries:
    meta, name = item.split('\t', 1)
    if not allowed.fullmatch(name) or meta.split()[0] not in ('100644','100755'):
        raise SystemExit('Unexpected tracked path: '+name)
    blob = git('cat-file','blob',meta.split()[1])
    if len(blob)>256000 or b'\0' in blob or sensitive.search(blob):
        raise SystemExit('Manual review required: '+name)
    if name.endswith('.svg'):
        import xml.etree.ElementTree as ET
        tags = {'svg','title','rect','text','defs','radialGradient','linearGradient',
                'stop','pattern','path','circle','polyline'}
        for el in ET.fromstring(blob).iter():
            if el.tag.split('}')[-1] not in tags or any(
                    key.lower().startswith('on') or 'href' in key.lower() or
                    ('url(' in value and 'url(#' not in value)
                    for key, value in el.attrib.items()):
                raise SystemExit('Unexpected SVG content: '+name)
    if name.endswith('.py'):
        ast.parse(blob, name)
print('Index checked:',len(entries),'entries')
