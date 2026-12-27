"""Rebuild the median box adapter of protocol A and write thirtytwo/settings/adapter.json.

As in training/protocol_a.py: fit_box_adapter on the training X-rays with the clean tooth detector's boxes
(teeth_clean.pkl). Needs DENTEX (training labels) and the assets; the deployed app only reads the JSON.
"""
import json
import pickle

from common import C, keys, sets
from thirtytwo.core.boxes import fit_box_adapter
from thirtytwo.core.labels import DIS


def fit():
    teeth = pickle.loads((C.ASSETS / 'teeth_clean.pkl').read_bytes())
    return fit_box_adapter(sets()['dis_train']['images'], teeth, keys('A_train'))


def table(adapter, counts):
    return [dict(disease=d, name=DIS[d], upper=up, jaw='upper' if up else 'lower', offsets=list(m),
                 pairs=counts.get((d, up), 0)) for (d, up), m in sorted(adapter.items())]


if __name__ == '__main__':
    adapter, counts = fit()
    doc = dict(
        description='Median box adapter of protocol A: for each disease and jaw, the median offset of each edge of '
                    'the annotated disease box from the found tooth box, in tooth widths (dx1, dx2) and heights '
                    '(dy1, dy2). Both tooth classifiers place their boxes with it (box source picked on validation).',
        fitted_with='core.boxes.fit_box_adapter(DENTEX training records, assets/teeth_clean.pkl, '
                    'assets/keys/A_train.txt), min_count=20',
        table=table(adapter, counts))
    p = C.SETTINGS / 'adapter.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + '\n', newline='\n')
    print(f'wrote {p}: {len(adapter)} entries')
    for r in doc['table']:
        print(f"  {r['name']:18s} {r['jaw']:5s} pairs {r['pairs']:4d}  " + ' '.join(f'{v:+.4f}' for v in r['offsets']))
