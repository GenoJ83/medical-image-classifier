from typing import List, Sequence, Tuple


def extract_2d_tiles(grid: Sequence[Sequence[float]], tile_size: int, stride: int) -> List[Tuple[int, int, List[List[float]]]]:
    """Extracts overlapping 2D image patches with top-left (row, col) coordinates."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    tiles: List[Tuple[int, int, List[List[float]]]] = []
    for r in range(0, rows - tile_size + 1, stride):
        for c in range(0, cols - tile_size + 1, stride):
            patch = [list(grid[r + dr][c : c + tile_size]) for dr in range(tile_size)]
            tiles.append((r, c, patch))
    return tiles
