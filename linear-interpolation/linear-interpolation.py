def linear_interpolation(values: list) -> list:
    """
    Returns a copy with every missing value interpolated.
    """
    # Write code here
    n = len(values)
    if n == 0:
        return []

    result: list[int | float] = list(values)
    left = 0

    for right in range(1, n):
        if result[right] is not None:
            gap_len = right - left
            if gap_len > 1:
                v_left = result[left]
                v_right = result[right]
                step = (v_right - v_left) / gap_len
                for j in range(left + 1, right):
                    result[j] = v_left + step * (j - left)
            left = right

    return result

    pass