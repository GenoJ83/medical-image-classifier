from src.domain_extensions.clinical_metrics import dice_coefficient, iou_score, sensitivity_at_specificity
from src.domain_extensions.patch_tiler import extract_2d_tiles


def test_dice_iou_and_operating_point():
    t = [1, 1, 0, 0]
    p = [1, 0, 1, 0]
    assert dice_coefficient(t, p) == 0.5
    assert abs(iou_score(t, p) - 1.0 / 3.0) < 1e-5

    op = sensitivity_at_specificity([1, 1, 0, 0, 0, 0], [0.95, 0.70, 0.60, 0.30, 0.20, 0.10], min_specificity=0.95)
    assert op["specificity"] == 1.0
    assert op["sensitivity"] == 1.0


def test_extract_2d_tiles():
    img = [[float(r * 4 + c) for c in range(4)] for r in range(4)]
    tiles = extract_2d_tiles(img, tile_size=2, stride=2)
    assert len(tiles) == 4
    assert tiles[0][0] == 0 and tiles[0][1] == 0
