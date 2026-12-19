"""Check the six performed scores without opening the instrument or rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Recital/Pianist/Resonance'))


def main():
    import score_take as score
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='also check a flat directory of downloaded release assets')
    args = parser.parse_args()
    archive = json.loads((ROOT / 'archive.json').read_text(encoding='utf8'))
    piano = score.mechanics()
    failures = []
    for name, expected in archive['examples'].items():
        path = ROOT / 'examples' / name
        doc = score.load(path)
        plan = score.plan(doc, piano)
        controls = score.tracks(piano, plan)
        matches = (
            score.digest(path.read_bytes()) == expected['plan_sha256']
            and piano.engine.signature(controls) == expected['controls_sha256']
            and len(plan.r) == expected['attacks']
            and abs(plan.feet.seconds - expected['seconds']) < 1e-6
        )
        print('OK' if matches else 'DIFF', name, len(plan.r), 'attacks', plan.feet.seconds, 's', flush=True)
        if not matches:
            failures.append(name)
        del controls, plan
    if args.assets:
        for name, expected in archive['assets'].items():
            path = args.assets / name
            with path.open('rb') as f:
                matches = hashlib.file_digest(f, 'sha256').hexdigest() == expected
            print('OK' if matches else 'DIFF', name, flush=True)
            if not matches:
                failures.append(name)
    if failures:
        sys.exit('Reference mismatch. Check the files, CPU and math libraries. ' + ', '.join(failures))


if __name__ == '__main__':
    main()
