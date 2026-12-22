import json
from shelf_vision.__main__ import main
from shelf_vision.image import write_image
from shelf_vision.synthetic import generate_scene


def test_cli_detects_in_generated_scene(tmp_path, capsys):
    scene = generate_scene(seed=1, noise_sigma=5.0)
    path = tmp_path / "scene.pgm"
    write_image(scene.image, path)
    assert main([str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["info"]["kept"] == len(payload["boxes"]) >= 10
