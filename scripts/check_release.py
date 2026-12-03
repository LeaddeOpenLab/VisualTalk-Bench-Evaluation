"""Check and optionally archive the explicit public source file set."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TOP = {'README.md', 'README.zh-CN.md', 'LICENSE', 'pyproject.toml', 'MANIFEST.in', '.gitignore', '.env.example'}
TREES = {'presentation_bench':{'.py'}, 'tests':{'.py'}, 'scripts':{'.py'},
         'docs':{'.md', '.json'}, 'examples':{'.md', '.json', '.jsonl', '.csv'},
         'patches':{'.patch', '.md'}, '.github/workflows':{'.yml'}}
PATTERNS = {
    'private absolute path': re.compile(r'/(?:dh-nas(?:-dev)?|home)/[A-Za-z0-9_.-]+/'),
    'private key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential token': re.compile(r'\b(?:sk-[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16})\b'),
    'private IPv4 address': re.compile(r'(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])'),
}


def sources():
    paths = [ROOT/name for name in TOP]
    paths.append(ROOT/'examples/media/edu_math_011_q01__scene-01.mp4')
    for directory, suffixes in TREES.items():
        paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file()
                     and p.suffix in suffixes and '__pycache__' not in p.parts)
    return sorted(paths)


def check(paths):
    errors, hashes = [], {}
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if path.is_symlink() or not path.is_file():
            errors.append(relative+': missing file or symlink')
            continue
        raw = path.read_bytes()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        if relative == 'examples/media/edu_math_011_q01__scene-01.mp4':
            continue
        text = raw.decode('utf-8')
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                errors.append(relative+': '+label)  # never print a matched secret
        if path.suffix == '.py':
            tree = ast.parse(text, filename=relative)
            if relative.startswith('presentation_bench/'):
                for node in ast.walk(tree):
                    names = []
                    if isinstance(node, ast.ImportFrom) and node.module:
                        if node.level:
                            base = path.parent
                            for _ in range(node.level - 1):
                                base = base.parent
                            names.append(base.joinpath(*node.module.split('.')))
                        elif node.module.startswith('presentation_bench'):
                            names.append(ROOT.joinpath(*node.module.split('.')))
                    elif isinstance(node, ast.Import):
                        names.extend(ROOT.joinpath(*item.name.split('.')) for item in node.names
                                     if item.name.startswith('presentation_bench'))
                    for name in names:
                        if not name.with_suffix('.py').is_file() and not (name/'__init__.py').is_file():
                            errors.append(relative+': missing package import '+name.relative_to(ROOT).as_posix())
        if path.suffix == '.json':
            json.loads(text)
    if errors:
        raise ValueError('\n'.join(errors))
    return {'format':'visualbench-source-manifest-v1', 'files':hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='new .tar.gz output path; runtime files are never included')
    args = parser.parse_args()
    try:
        paths = sources()
        manifest = check(paths)
        if args.archive:
            if args.archive.exists():
                raise ValueError('archive already exists; choose a new output filename')
            args.archive.parent.mkdir(parents=True, exist_ok=True)
            def public_metadata(info):
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                return info
            with tarfile.open(args.archive, 'x:gz') as archive:
                for path in paths:
                    archive.add(path, arcname='visualbench-evaluation/'+path.relative_to(ROOT).as_posix(),
                                recursive=False, filter=public_metadata)
                data = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
                info = tarfile.TarInfo('visualbench-evaluation/SOURCE_MANIFEST.json')
                info.size = len(data)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
        print(json.dumps({'status':'passed', 'files':len(paths), 'archive':str(args.archive) if args.archive else None}))
    except (ValueError, OSError, SyntaxError) as exc:
        parser.exit(1, str(exc)+'\n')


if __name__ == '__main__':
    main()
