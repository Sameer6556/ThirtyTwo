"""Settings of a training run. The defaults are the run that made the released weights and the reported numbers."""

from dataclasses import dataclass, field, fields


@dataclass
class TrainConfig:
    # what to run
    quick: bool = False  # short schedules, to try the pipeline out
    final: bool = True  # all classifier variants and seeds; False = one seed, crop-only classifier
    self_train: bool = True  # teacher-student rounds on the DENTEX X-rays without diagnosis labels
    st_trial: bool = False  # self-training on one protocol-B split only
    run_protocol_a: bool = True  # official split, reported on the 50 official validation X-rays
    run_protocol_b: bool = True  # random 80:20 splits of the 705 annotated X-rays
    run_yolo_baseline_a: bool = True
    run_yolo_baseline_b: bool = True
    val_a: int = 70  # protocol A: X-rays held out of the 705 to pick every setting
    # file tags: finished work is found again by these names
    run_tag: str = 'v15'
    cls_tag: str = 'v9'
    st_tag: str = 'v11'

    # detectors
    tooth_model: str = 'yolo11s.pt'  # finds and numbers teeth
    dis_model: str = 'yolo11m.pt'  # the plain YOLO baseline
    det_imgsz: int = 1024
    long_side: int = 1280  # X-rays are exported as JPEGs with this long side
    tooth_epochs: int = 100
    dis_epochs: int = 80
    det_batch: int = 16  # over all GPUs
    det_workers: int = 4
    det_plots: bool = True  # training curves and example pictures of every YOLO, in scratch/runs
    sharp_yolo: bool = True  # also train the plain YOLO at det_imgsz_hi
    det_imgsz_hi: int = 1280
    det_batch_hi: int = 8
    ensemble_control: bool = True  # the plain YOLO with a second seed: does ours add more than a second detector?

    # tooth classifier
    cls_backbone: str = 'convnext_nano.in12k_ft_in1k'
    cls_epochs: int = 12
    cls_img_bs: int = 2  # X-rays per GPU per step, about 30 tooth crops each
    crop_h: int = 384
    crop_w: int = 224
    cls_extra: str = ''  # extra arguments for thirtytwo.twinarch.train
    variants_a: list = field(default_factory=lambda: ['single', 'twin', 'arch', 'full'])
    variants_b: list = field(default_factory=lambda: ['single', 'full'])
    seeds_a: list = field(default_factory=lambda: [0, 1, 2])
    seeds_b: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    confirm_seeds: list = field(default_factory=lambda: [3, 4])  # splits made once, with the method frozen
    box_adapter: bool = True  # move tooth boxes to the style of the annotated disease boxes
    box_src: str = 'both'  # learned boxes from the tooth token and the feature map

    # fusion and test-time augmentation
    fusion: bool = True
    tta: bool = True
    cls_tta: int = 5  # fixed views per crop
    coco_topk: int | None = None  # None: pycocotools applies its own limit

    # self-training, round 1
    st_yolo_epochs: int = 12
    st_lab_repeat: int = 3  # each annotated X-ray is listed this often next to the pseudo-labelled ones
    st_pool_ratio: float = 1.0  # pseudo-labelled X-rays per annotated one, student classifier
    st_pseudo_w: float = 0.5  # loss weight of a pseudo-labelled tooth
    st_soft_cls: float = 0.5  # share of the classifiers in a soft label, the rest comes from the YOLOs
    st_min_conf: float = 0.01
    st_min_gt: int = 25  # validation boxes a disease needs for its own score threshold
    # rounds 2 and 3, and the final fusion
    later_rounds: bool = True
    st2_yolo11: bool = True
    st2_yolo26: str | None = 'yolo26m.pt'
    st2_yolo26l: str | None = None
    st3: bool = True
    st3_model: str = 'yolo26m.pt'
    det_imgsz_xhi: int = 1536
    det_batch_xhi: int = 6
    # tried and dropped: both scored lower on split 0
    finetune_students: bool = False
    ft_epochs: int = 15
    ft_lr: float = 0.0002
    ft_close_mosaic: int = 5
    st2_cls: bool = False

    # clean evaluation
    clean_eval: bool = True  # validation and test X-rays are cropped by a tooth detector that never saw them
    eval_crop_id0: int = 30_000_000  # crop ids of the clean crops
    dup_hard: float = 0.17  # thumbnail distance below which two files are the same X-ray
    dup_soft: float = 0.30  # closer than this to an annotated X-ray: kept away from the clean tooth detector
    audit_orb: bool = True
    audit_max_pairs: int = 800

    # session
    smoke_test: bool = True
    time_budget_h: float = 11.3  # protocol B starts a split only if it should end before this many hours
    split_safety: float = 1.1


def make_config(quick=False, final=True, **overrides):
    """The paper settings, or shorter ones: quick = short schedules, final=False = one seed and one variant."""
    cfg = TrainConfig(quick=quick, final=final)
    if quick:
        cfg.tooth_epochs = cfg.dis_epochs = 40
        cfg.cls_epochs, cfg.cls_tta = 10, 2
        cfg.st_yolo_epochs = cfg.ft_epochs = 3
    if not final:
        cfg.cls_tag = 'v6'
        cfg.variants_a = cfg.variants_b = ['single']
        cfg.seeds_a, cfg.seeds_b = [0], [0]
    known = {f.name for f in fields(TrainConfig)}
    for name, value in overrides.items():
        if name not in known:
            raise ValueError(f'unknown setting {name!r}')
        setattr(cfg, name, value)
    if not cfg.self_train:
        cfg.later_rounds = cfg.st3 = False
    return cfg
