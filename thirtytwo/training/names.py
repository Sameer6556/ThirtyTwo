"""Row names of the result tables. The saved results use exactly these names, so changing one breaks the comparison."""

# our tooth classifier and its variants
NAMES = {
    'single': 'crop only',
    'twin': 'crop + twin asymmetry',
    'arch': 'crop + arch context',
    'full': 'TwinArch (twin + arch)',
}

# plain YOLO detectors: a second seed and a sharper one as controls
YOLO_S1 = 'plain YOLO, seed 1 (control)'
YOLO_HI = 'plain YOLO at 1280'
YOLO_PAIR = 'YOLO + YOLO seed 1, fused (control)'
YOLO_TRIO = 'YOLO + YOLO seed 1 + YOLO 1280, fused (control)'

# a classifier fused with the first YOLO, with the second one, with both
FUSED = ' + YOLO, fused'
FUSED_S1 = ' + YOLO seed 1, fused'
FUSED_BOTH = ' + both YOLOs, fused'
C_TRIO = 'crop only + three YOLOs, fused'

# round 1 of self-training
ST_YOLO = 'self-trained YOLO (1280)'
ST_CLS = 'self-trained crop only'
ST_FT = ST_YOLO + ', fine-tuned on annotated'
ST_PAIR = ST_CLS + ' + self-trained YOLO, fused'
DET_ALL = 'four YOLOs incl. self-trained, fused (control)'
OURS_ALL = 'ours, everything: 3 classifiers + 4 YOLOs, fused'
OURS_ALL_PC = OURS_ALL + ', weights per disease'
OURS_ALL_DB = OURS_ALL + ', detector boxes allowed'
R1_OURS = 'v12 round 1: crop only + self-trained crop only + 4 YOLOs, fused'
R1_DET = 'v12 round 1: the same 4 YOLOs, fused (control)'

# round 2
ST2_YOLO = 'round-2 self-trained YOLO (1280)'
ST2_FT = ST2_YOLO + ', fine-tuned on annotated'
ST2_Y26 = 'round-2 self-trained YOLO26m (1280)'
ST2_Y26_FT = ST2_Y26 + ', fine-tuned on annotated'
ST2_Y26L = 'round-2 self-trained YOLO26l (1280)'
ST2_CLS = 'round-2 self-trained crop only'
R2_OURS = 'v14 round 2: classifiers + self-trained YOLOs (+ plain YOLOs), fused'
R2_DET = 'v14 round 2: the same YOLOs, fused (control)'

# round 3 and the final system
ST3_YOLO = 'round-3 self-trained YOLO26m (1536)'
OURS_FINAL = 'ours v14: classifiers + self-trained YOLOs incl. round 3 (+ plain YOLOs), fused'
DET_FINAL = 'v14: the same YOLOs, fused (control)'
OURS_BEST = 'ours v14 headline (round 1, 2 or 3, TTA or not: picked on validation)'

TTA_SFX = ' + TTA'

# file tags of the pseudo labels and students of rounds 2 and 3
ST2_TAG = 'v12'
ST3_TAG = 'v14'

MAIN_COLS = ['model', 'seed', 'boxes', 'diag_AP', 'diag_AP50', 'diag_AP75', 'diag_AR', 'enum_AP', 'quad_AP', 'val_diag_AP',
             'chosen']
UL_COLS = ['model', 'seed', 'diag_AP', 'diag_AP50', 'ul_AP', 'ul_AP50', 'ul_old_AP', 'ul_old_AP50']
