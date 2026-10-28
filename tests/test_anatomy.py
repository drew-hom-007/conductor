import json

import numpy as np
import pytest
from shapes import capsule, straight_vessel

from conductor.core.anatomy import AnatomyMap, category
from conductor.io import save_nifti


@pytest.mark.parametrize("name, kind", [
    ("common_carotid_artery_left", "artery"),
    ("brachiocephalic_trunk", "artery"),
    ("brachiocephalic_vein_left", "vein"),
    ("internal_jugular_vein_right", "vein"),
    ("superior_vena_cava", "vein"),
    ("vertebrae_C5", "bone"),
    ("clavicula_left", "bone"),
    ("rib_left_3", "bone"),
    ("thyroid_gland", "other"),
])
def test_category(name, kind):
    assert category(name) == kind


def artery_and_vein():
    artery = straight_vessel()
    vein = capsule(artery.shape, (30, 20, 30), (70, 20, 30), 3.0)
    labels = np.zeros(artery.shape, np.int16)
    labels[artery] = 1
    labels[vein] = 2
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_left", 2: "internal_jugular_vein_left"}})
    return artery, vein, anatomy


def test_describe_a_region_inside_a_vein():
    artery, vein, anatomy = artery_and_vein()
    region = np.zeros_like(artery)
    region[48:52, 19:22, 29:32] = True
    d = anatomy.describe(region, (1.0, 1.0, 1.0), near_mm=8.0)
    assert d["inside"] == {"internal_jugular_vein_left": 1.0}
    assert d["share_by_kind"] == {"vein": 1.0, "none": 0.0}
    assert "common_carotid_artery_left" in d["nearby"]


def test_structure_and_kind_masks():
    artery, vein, anatomy = artery_and_vein()
    assert np.array_equal(anatomy.structure("internal_jugular_vein_left"), vein)
    assert anatomy.structure("not_there") is None
    assert np.array_equal(anatomy.mask_of("artery"), artery)


def test_load_reads_label_files(tmp_path):
    artery, vein, anatomy = artery_and_vein()
    save_nifti(anatomy.maps["t"], np.eye(4), tmp_path / "t.nii.gz")
    (tmp_path / "labels.json").write_text(json.dumps({"t": {"1": "common_carotid_artery_left",
                                                             "2": "internal_jugular_vein_left"}}))
    loaded = AnatomyMap.load(tmp_path)
    assert np.array_equal(loaded.structure("internal_jugular_vein_left"), vein)
