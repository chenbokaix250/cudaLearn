"""模拟 CUDA 矩阵转置，打印首个 warp 的地址和共享内存 bank 编号。"""

import argparse


TILE_SIZE = 32
BLOCK_ROWS = 8


def transpose(matrix, width, height, padding=None):
    output = [None] * len(matrix)
    for by in range((height + TILE_SIZE - 1) // TILE_SIZE):
        for bx in range((width + TILE_SIZE - 1) // TILE_SIZE):
            tile = [[None] * (TILE_SIZE + (padding or 0)) for _ in range(TILE_SIZE)]
            for ty in range(BLOCK_ROWS):
                for tx in range(TILE_SIZE):
                    for local_y in range(ty, TILE_SIZE, BLOCK_ROWS):
                        x = bx * TILE_SIZE + tx
                        y = by * TILE_SIZE + local_y
                        if x < width and y < height:
                            value = matrix[y * width + x]
                            if padding is None:
                                output[x * height + y] = value
                            else:
                                tile[local_y][tx] = value
            if padding is None:
                continue
            # The preceding loops finish the entire tile load, modeling the block barrier.
            for ty in range(BLOCK_ROWS):
                for tx in range(TILE_SIZE):
                    for local_y in range(ty, TILE_SIZE, BLOCK_ROWS):
                        out_x = by * TILE_SIZE + tx
                        out_y = bx * TILE_SIZE + local_y
                        if out_x < height and out_y < width:
                            output[out_y * height + out_x] = tile[tx][local_y]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, nargs="?", default=37)
    parser.add_argument("height", type=int, nargs="?", default=19)
    args = parser.parse_args()
    width, height = args.width, args.height
    if width < 1 or height < 1:
        parser.error("width and height must be positive")

    matrix = list(range(width * height))
    expected = [matrix[y * width + x] for x in range(width) for y in range(height)]
    for name, padding in (("naive", None), ("tiled", 0), ("tiled-padded", 1)):
        if transpose(matrix, width, height, padding) != expected:
            raise RuntimeError(f"{name}: incorrect transpose")
        print(f"{name}: PASS ({width} x {height})")

    read_lanes = range(min(width, 8))
    write_lanes = range(min(height, 8))
    print("first lanes, global byte offsets")
    print("  input load: ", [lane * 4 for lane in read_lanes])
    print("  naive store:", [lane * height * 4 for lane in read_lanes])
    print("  tiled store:", [lane * 4 for lane in write_lanes])
    for padding in (0, 1):
        banks = [lane * (TILE_SIZE + padding) % 32 for lane in range(32)]
        print(f"  shared column read, padding={padding}: {len(set(banks))} distinct banks")


if __name__ == "__main__":
    main()
