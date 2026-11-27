"""Phase 3 Cross-Subject & Cross-Modality 3D `PerceiverCoordReadIn` Foundation Model."""

from neuroflow.cross_subject.multi_subject_store import (
    ALL_DUTCH_SUBJECTS,
    HELDOUT_UNSEEN_SUBJECTS,
    MelArticulatoryTeacher,
    Phase3CrossSubjectStore,
    SEEG3DSubjectPack,
    SEEGSubjectSplit,
    build_or_load_phase3_cross_subject_store,
    build_t15_utah_3d_coords_512,
    train_or_load_mel_articulatory_teacher,
)
from neuroflow.cross_subject.train_phase3_foundation import (
    Phase3FoundationResult,
    benchmark_unseen_subjects_and_cross_modal,
    train_or_load_phase3_foundation_model,
)

__all__ = [
    "ALL_DUTCH_SUBJECTS",
    "HELDOUT_UNSEEN_SUBJECTS",
    "MelArticulatoryTeacher",
    "Phase3CrossSubjectStore",
    "Phase3FoundationResult",
    "SEEG3DSubjectPack",
    "SEEGSubjectSplit",
    "benchmark_unseen_subjects_and_cross_modal",
    "build_or_load_phase3_cross_subject_store",
    "build_t15_utah_3d_coords_512",
    "train_or_load_mel_articulatory_teacher",
    "train_or_load_phase3_foundation_model",
]
