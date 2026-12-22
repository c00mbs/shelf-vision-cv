from shelf_vision.components import Box, label_components
from shelf_vision.template import find_matches, match_template, ncc_at


def test_two_components_4conn():
    binary = [[1, 1, 0, 1],
              [1, 0, 0, 1],
              [0, 0, 0, 0]]
    _labels, comps = label_components(binary, connectivity=4)
    assert len(comps) == 2
    assert sorted(c.area for c in comps) == [2, 3]
    assert comps[0].box == Box(0, 0, 2, 2)


def test_diagonal_8conn_merges():
    binary = [[1, 0], [0, 1]]
    assert len(label_components(binary, connectivity=4)[1]) == 2
    assert len(label_components(binary, connectivity=8)[1]) == 1


def test_box_iou():
    a, b = Box(0, 0, 10, 10), Box(5, 0, 15, 10)
    assert abs(a.iou(b) - 50 / 150) < 1e-12
    assert a.iou(a) == 1.0
    assert a.iou(Box(20, 20, 30, 30)) == 0.0


def _scene_with_template():
    template = [[10, 200, 10], [200, 10, 200], [10, 200, 10]]
    grid = [[40] * 12 for _ in range(10)]
    for y in range(3):
        for x in range(3):
            grid[4 + y][7 + x] = template[y][x]
    return grid, template


def test_ncc_finds_exact_template():
    grid, template = _scene_with_template()
    score, box, _scores = match_template(grid, template)
    assert score > 0.999
    assert box == Box(7, 4, 10, 7)


def test_ncc_brightness_invariance():
    grid, template = _scene_with_template()
    # affine transform of the patch: a*v + b must keep NCC ~ 1
    bright = [[min(255, round(v * 0.5 + 60)) for v in row] for row in grid]
    assert ncc_at(bright, template, 7, 4) > 0.99


def test_find_matches_threshold():
    grid, template = _scene_with_template()
    matches = find_matches(grid, template, threshold=0.95)
    assert len(matches) == 1 and matches[0][1] == Box(7, 4, 10, 7)
    assert find_matches(grid, template, threshold=1.01) == []
