def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    # Write code here
    rank_map = {category: idx for idx, category in enumerate(ordering)}
    return [rank_map[value] for value in values]
    pass