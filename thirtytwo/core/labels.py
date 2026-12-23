"""Disease classes, FDI tooth numbers and contralateral twins."""

DIS = ['Caries', 'Deep Caries', 'Periapical Lesion', 'Impacted']   # our fixed order

LABEL_COLS = ['y_caries', 'y_deep', 'y_peri', 'y_impacted']

# Order used in the HierarchicalDet/DENTEX json files, only used if categories_3 is missing.
DEFAULT_DIS_IDS = {0: 'Impacted', 1: 'Caries', 2: 'Periapical Lesion', 3: 'Deep Caries'}

TWIN_Q = {1: 2, 2: 1, 3: 4, 4: 3}

_TR = str.maketrans({'ç': 'c', 'Ç': 'c', 'ü': 'u', 'Ü': 'u', 'ö': 'o', 'Ö': 'o', 'ğ': 'g', 'Ğ': 'g',
                     'ş': 's', 'Ş': 's', 'ı': 'i', 'İ': 'i'})


def norm_dis(name):
    """English training names and the Turkish names used in the official test labels
    (cürük = caries, derin cürük = deep caries, gömülü = impacted, periapikal lezyon = periapical lesion)."""
    n = str(name).translate(_TR).lower().strip()
    if 'impact' in n or 'gomulu' in n:
        return 'Impacted'
    if 'periap' in n or 'lezyon' in n or 'lesion' in n:
        return 'Periapical Lesion'
    if 'deep' in n or 'derin' in n:
        return 'Deep Caries'
    if 'carie' in n or 'curuk' in n:
        return 'Caries'
    return None


def fdi_to_cls(q, n):
    return (int(q) - 1) * 8 + (int(n) - 1)


def cls_to_fdi(c):
    c = int(c)
    return c // 8 + 1, c % 8 + 1


def twin_of(q, n):
    return TWIN_Q[int(q)], int(n)


def tooth_cls(a):
    if 'q' in a and 'n' in a and 1 <= a['q'] <= 4 and 1 <= a['n'] <= 8:
        return fdi_to_cls(a['q'], a['n'])
    return None


def disease_cls(a):
    return a.get('d')


TOOTH_NAMES = [str(10 * (c // 8 + 1) + (c % 8 + 1)) for c in range(32)]
