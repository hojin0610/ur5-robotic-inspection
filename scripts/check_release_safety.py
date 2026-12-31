"""Scan the repository for content that should not be published (run before pushing changes).

Checks every file except outputs/ and .git/ for:
  FAIL  absolute home-directory paths, e-mail addresses, private-network IP addresses, SSH / private keys,
        API tokens, host names in stored JSON, and any term given with --terms
  WARN  Korean text (comments in archived code), PNG text chunks, large files (> 20 MB)
Binary files (USD crate, npz/npy, png) are scanned for printable strings as well.

Project-specific terms (names of people, machines, internal folders) belong in a local file outside the
repository, one regular expression per line ('#' starts a comment), passed with --terms.

Run: python scripts/check_release_safety.py [--list] [--terms FILE]      exit status 1 if any FAIL is found
"""
import argparse
import re
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
TEXT = {'.py', '.md', '.json', '.csv', '.txt', '.usda', '.yaml', '.yml', '.cfg', '.toml', '.sh', ''}
FAIL = {
    'absolute path': r'(/home/[A-Za-z0-9_]+|/Users/[A-Za-z0-9_]+|[A-Za-z]:\\\\?Users|/mnt/[a-z])',
    'e-mail': r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|kr|org|net|edu|ac\.kr|re\.kr)\b',
    'IP address': r'\b(?:(?:10|127|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.)\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b',
    'private key / SSH': r'(BEGIN [A-Z ]*PRIVATE KEY|ssh-(?:rsa|ed25519|dss) AAAA|id_rsa|id_ed25519|authorized_keys|known_hosts|\bssh\s+[a-z0-9_]+@)',
    'token / secret': r'(ghp_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[bp]-|(?i:password|passwd|api[_-]?key|secret[_-]?key)\s*[:=]\s*\S)',
    'host name': r'(?i:"hostname"\s*:\s*"(?!<redacted>)[^"]+")',
}
WARN = {'Korean text': r'[\uac00-\ud7a3]'}
CFAIL = {k: re.compile(v) for k, v in FAIL.items()}
CWARN = {k: re.compile(v) for k, v in WARN.items()}


def png_text(data):
    out, i = [], 8
    while i + 8 <= len(data):
        n = int.from_bytes(data[i:i + 4], 'big'); typ = data[i + 4:i + 8]; body = data[i + 8:i + 8 + n]
        if typ in (b'tEXt', b'iTXt'):
            out.append(body.decode('latin-1', 'replace'))
        elif typ == b'zTXt':
            k, _, rest = body.partition(b'\0')
            try:
                out.append(k.decode('latin-1') + ': ' + zlib.decompress(rest[1:]).decode('latin-1', 'replace'))
            except zlib.error:
                pass
        i += 12 + n
    return out


def strings(data, n=6):
    return '\n'.join(m.group().decode('latin-1') for m in re.finditer(rb'[\x20-\x7e]{%d,}' % n, data))


ap = argparse.ArgumentParser(); ap.add_argument('--list', action='store_true', help='print every hit')
ap.add_argument('--terms', help='file with additional project-specific patterns (kept outside the repository)')
args = ap.parse_args()
if args.terms:
    terms = [t.strip() for t in Path(args.terms).read_text(encoding='utf-8').splitlines()]
    terms = [t for t in terms if t and not t.startswith('#')]
    if terms:
        CFAIL['project term'] = re.compile('|'.join(f'(?:{t})' for t in terms))
    print(f'{len(terms)} project-specific patterns from --terms')
fails, warns, nfiles = [], [], 0
for p in sorted(REPO.rglob('*')):
    if not p.is_file() or 'outputs' in p.relative_to(REPO).parts[:1] or p == SELF or '.git' in p.parts:
        continue
    nfiles += 1
    rel = p.relative_to(REPO).as_posix()
    raw = p.read_bytes()
    if p.suffix.lower() in TEXT:
        text = raw.decode('utf-8', 'replace')
    else:
        text = strings(raw)
        if p.suffix.lower() == '.png':
            chunks = [c for c in png_text(raw) if not c.startswith('Software\x00Matplotlib')]
            if chunks:
                warns.append((rel, 'PNG text chunk', '; '.join(chunks)[:120]))
                text += '\n' + '\n'.join(chunks)
    if p.stat().st_size > 20 * 2 ** 20:
        warns.append((rel, 'large file', f'{p.stat().st_size / 2 ** 20:.1f} MB'))
    for ln, line in enumerate(text.splitlines(), 1):
        for k, rx in CFAIL.items():
            m = rx.search(line)
            if m:
                fails.append((rel, k, f'line {ln}: …{line[max(0, m.start() - 40):m.end() + 40].strip()}…'))
        for k, rx in CWARN.items():
            if rx.search(line):
                warns.append((rel, k, f'line {ln}'))

print(f'scanned {nfiles} files')
by = {}
for rel, k, _ in warns:
    by.setdefault((k, rel), 0); by[(k, rel)] += 1
for (k, rel), n in sorted(by.items()):
    print(f'  WARN {k:16} {rel} ({n})')
for rel, k, ctx in fails:
    print(f'  FAIL {k:16} {rel}: {ctx}' if args.list or len(fails) < 60 else '', end='\n' if args.list or len(fails) < 60 else '')
print(f'FAIL: {len(fails)}   WARN: {len(warns)}')
sys.exit(1 if fails else 0)
