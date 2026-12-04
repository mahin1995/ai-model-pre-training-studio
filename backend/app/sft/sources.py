"""Catalog of the source manuals and their families (Step 15 Phase D).

A family is the unit that is assigned to one split: a top-level section such as
OM-A 7.5 or OM-D 1.4. An example's family is found by locating its excerpt,
verbatim, in the source text, never taken from the draft, so an example cannot
claim a family it does not come from.
"""
from bisect import bisect_right
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import threading

from ..datasets.storage import DatasetError

PAGE_MARKER = re.compile(r'\n---\n<a id="p\d+"></a>\n\*\*PDF page \d+\*\*\n')
HEADING = re.compile(r'^(#{1,6})[ \t]*(.+?)[ \t]*$')
CLAUSE = re.compile(r'^(\d+)\.(\d+)(?:\.\d+)*\b')
TOC_LINE = re.compile(r'…{2,}|\.{4,}|\bPage \d+\s*$')

# (document id, file, label, how families are found)
DOCUMENTS = [
    ('om-a-7', 'Section_7_Flight_and_Duty_Time.md', 'OM-A', 'om-a-7'),
    ('om-a-4.4', 'section_4_4_scheduling.md', 'OM-A', 'single:OM-A 4.4'),
    ('om-d', 'OM-D_Full_English.md', 'OM-D', 'om-d'),
    ('om-d-training-summary', 'OM-D_Training_Summary.md', 'OM-D summary', 'single:OM-D Training Summary'),
    ('ppc-rule', 'PPC Rule.pdf', 'PPC Rule', 'reserved:PPC Rule'),
]

# Proposed split plan (owner confirms on the Fine-tuning page). Unlisted families train.
PROPOSED_SPLITS = {
    'OM-A 7.5': 'validation', 'OM-A 4.4': 'validation', 'OM-D 1.4': 'validation',
    'OM-D 3.8': 'test', 'PPC Rule': 'test',
    # A derived summary that restates PPC and recurrent-training rules: keep it out of every split.
    'OM-D Training Summary': 'excluded',
}
SPLITS = ('train', 'validation', 'test', 'excluded')


def normalize(text: str) -> str:
    """Source text as excerpts quote it: LF newlines, no PDF page markers, at most one blank line."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = PAGE_MARKER.sub('\n', text)
    return re.sub(r'\n{3,}', '\n\n', text)


@dataclass
class Document:
    id: str
    file: str
    label: str
    sha256: str
    text: str | None
    starts: list[int] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)

    def family_at(self, offset: int) -> str:
        return self.families[max(0, bisect_right(self.starts, offset) - 1)]


def _family_rule(rule: str, level: int, title: str, section: int | None):
    """Return (new family or None, new OM-D section number)."""
    if rule == 'om-a-7':
        match = CLAUSE.match(title)
        if level == 2 and match and match[1] == '7':
            return f'OM-A 7.{match[2]}', section
        return None, section
    # OM-D: "# Section N" opens a section; X.Y headings inside it open families.
    top = re.match(r'^Section (\d+)\b', title)
    if level == 1 and top:
        number = int(top[1])
        return f'OM-D Section {number}', number
    match = CLAUSE.match(title)
    if match and level >= 2 and section is not None:
        major, minor = int(match[1]), int(match[2])
        if major == section:
            return f'OM-D {major}.{minor}', section
        return f'OM-D Section {section} ({major}.{minor})', section
    return None, section


def parse(document_id: str, file: str, label: str, rule: str, raw: bytes | None) -> Document:
    sha = hashlib.sha256(raw).hexdigest() if raw is not None else ''
    if rule.startswith('reserved:') or raw is None:
        return Document(document_id, file, label, sha, None, [0], [rule.split(':', 1)[1]])
    text = normalize(raw.decode('utf-8'))
    single = rule.split(':', 1)[1] if rule.startswith('single:') else None
    first = single or ('OM-A 7 (front matter)' if rule == 'om-a-7' else 'OM-D front matter')
    starts, families, sections = [0], [first], []
    section, offset = None, 0
    for line in text.split('\n'):
        heading = HEADING.match(line)
        if heading and not TOC_LINE.search(line):
            level, title = len(heading[1]), heading[2].strip('# ')
            if not single:
                family, section = _family_rule(rule, level, title, section)
                if family and family != families[-1]:
                    starts.append(offset)
                    families.append(family)
            clause = CLAUSE.match(title)
            sections.append({'offset': offset, 'level': level, 'title': title, 'clause': clause[0] if clause else None})
        offset += len(line) + 1
    doc = Document(document_id, file, label, sha, text, starts, families)
    for index, entry in enumerate(sections):  # A section runs to the next heading of the same or higher level.
        end = next((s['offset'] for s in sections[index + 1:] if s['level'] <= entry['level']), len(text))
        doc.sections.append({**entry, 'end': end, 'family': doc.family_at(entry['offset'])})
    return doc


class Catalog:
    def __init__(self, documents: list[Document]):
        self.documents = documents

    def families(self) -> list[dict]:
        seen = {}
        for doc in self.documents:
            for family in doc.families:
                seen.setdefault(family, {'family': family, 'document': doc.id, 'file': doc.file})
        return list(seen.values())

    def document(self, document_id: str) -> Document:
        return next(d for d in self.documents if d.id == document_id)

    def locate(self, excerpt: str) -> tuple[Document, str, int]:
        """Find the excerpt verbatim. Returns (document, family, offset)."""
        needle = normalize(excerpt).strip()
        if len(needle) < 20:
            raise DatasetError('The excerpt is too short to identify its source (at least 20 characters).')
        found = []
        for doc in self.documents:
            if doc.text is None:
                continue
            start = doc.text.find(needle)
            while start >= 0:
                found.append((doc, start))
                start = doc.text.find(needle, start + 1)
        if not found:
            raise DatasetError('The excerpt was not found verbatim in the source manuals. Quote the manual text exactly.')
        families = {(doc.id, doc.family_at(start), doc.family_at(start + len(needle) - 1)) for doc, start in found}
        if any(begin != end for _, begin, end in families):
            begin, end = next((b, e) for _, b, e in families if b != e)
            raise DatasetError(f'The excerpt spans two families ({begin} and {end}). Keep each excerpt inside one section.')
        if len({family for _, family, _ in families}) > 1:
            raise DatasetError('The same text appears in more than one family. Use a longer excerpt.')
        doc, start = found[0]
        return doc, doc.family_at(start), start


_cache: dict = {}
_lock = threading.Lock()


def load(directory: Path) -> Catalog:
    """Parse the manuals once per change of their contents."""
    stamps = []
    for _, file, _, _ in DOCUMENTS:
        path = directory / file
        stamps.append((file, path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else (file, None, None))
    key = (str(directory), tuple(stamps))
    with _lock:
        if key not in _cache:
            documents = []
            for document_id, file, label, rule in DOCUMENTS:
                path = directory / file
                if path.is_file() or rule.startswith('reserved:'):  # Reserved families exist even without text.
                    documents.append(parse(document_id, file, label, rule, path.read_bytes() if path.is_file() else None))
            _cache.clear()
            _cache[key] = Catalog(documents)
        return _cache[key]
