"""shelf-vision-cv: classical computer vision from scratch (stdlib only)."""
from .image import Image, parse_netpbm, read_image, write_image
from .filters import blur, gaussian_blur, sharpen, sobel, convolve
from .threshold import otsu_threshold, binarize, histogram
from .components import Box, Component, label_components
from .template import match_template, find_matches, ncc_at
from .synthetic import Scene, generate_scene, make_template
from .detect import detect_products, match_boxes
from .config import load_config, validate_config, DEFAULTS

__version__ = "0.1.0"
__all__ = ["Image", "parse_netpbm", "read_image", "write_image", "blur",
           "gaussian_blur", "sharpen", "sobel", "convolve", "otsu_threshold",
           "binarize", "histogram", "Box", "Component", "label_components",
           "match_template", "find_matches", "ncc_at", "Scene",
           "generate_scene", "make_template", "detect_products",
           "match_boxes", "load_config", "validate_config", "DEFAULTS",
           "__version__"]
