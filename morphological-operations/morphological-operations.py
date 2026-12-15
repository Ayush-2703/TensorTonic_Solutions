def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    # Write code here
    if not image or not image[0]:
        return image

    rows = len(image)
    cols = len(image[0])
    k_rows = len(kernel)
    k_cols = len(kernel[0])

    pad_h = k_rows // 2
    pad_w = k_cols // 2

    padded_cols = cols + 2 * pad_w
    padded = [[0] * padded_cols for _ in range(pad_h)]
    for r in range(rows):
        padded.append([0] * pad_w + image[r] + [0] * pad_w)
    padded.extend([[0] * padded_cols for _ in range(pad_h)])

    kernel_ones = [
        (m, n)
        for m in range(k_rows)
        for n in range(k_cols)
        if kernel[m][n] == 1
    ]

    output = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            if operation == "erode":
                if all(padded[i + m][j + n] == 1 for m, n in kernel_ones):
                    output[i][j] = 1
            elif operation == "dilate":
                if any(padded[i + m][j + n] == 1 for m, n in kernel_ones):
                    output[i][j] = 1
            else:
                raise ValueError(f"Unsupported operation: {operation}")

    return output
    pass