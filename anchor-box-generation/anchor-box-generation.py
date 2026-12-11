import math
def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    stride = image_size / feature_size

  # Precompute half-widths and half-heights in (scale, aspect_ratio) order
    half_dims = []
    for s in scales:
        for r in aspect_ratios:
           sqrt_r = math.sqrt(r)
           half_w = 0.5 * s * sqrt_r
           half_h = 0.5 * s / sqrt_r
           half_dims.append((half_w, half_h))

    anchors = []
  # Iterate over grid cells in row-major order: i (rows / y-axis), then j (cols / x-axis)
    for i in range(feature_size):
        cy = (i + 0.5) * stride
        for j in range(feature_size):
           cx = (j + 0.5) * stride
           for half_w, half_h in half_dims:
               anchors.append([cx - half_w, cy - half_h, cx + half_w, cy + half_h])

    return anchors
    pass