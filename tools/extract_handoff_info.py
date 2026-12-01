"""Extract SN handoff metadata from an HDF handoff file.

Reads only dataset metadata (dtype/rank/shape) and the small control arrays;
large cross-section / flux arrays are never loaded.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import h5py
import numpy as np


def _text(value) -> str:
    raw = np.asarray(value).ravel()[0]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace").strip()
    return str(raw).strip()


def _scalar(h5: h5py.File, path: str) -> int:
    return int(np.asarray(h5[path][()]).ravel()[0])


def extract(path: Path) -> dict:
    with h5py.File(path, "r") as h5:
        info: dict = {"file": str(path)}

        # 1. Group counts
        neu = _scalar(h5, "Input/TransportControls/NeuGroupNum")
        pho = _scalar(h5, "Input/TransportControls/PhoGroupNum")
        info["neu_group_num"] = neu
        info["pho_group_num"] = pho
        info["total_group_num"] = neu + pho

        # 2. SN order: solve N·(N+2) = the QuadSets direction count.
        quad = h5["Angle/QuadSets"]
        direction_num = quad.shape[0]
        info["quad_sets_shape"] = tuple(quad.shape)
        info["direction_num"] = direction_num
        root = math.isqrt(direction_num + 1)
        info["sn_order"] = root - 1 if root * root == direction_num + 1 else None

        # 3. P order from ScatterXS metadata only (never read values)
        xs = h5["CrossSection/ScatterInfo/ScatterXS"]
        final_g, init_g, mat_moments = xs.shape
        mat_num = _scalar(h5, "Input/General/MaterialNum")
        scatter_degree = mat_moments // mat_num - 1
        info["scatter_xs_dtype"] = str(xs.dtype)
        info["scatter_xs_rank"] = xs.ndim
        info["scatter_xs_shape"] = tuple(xs.shape)
        info["p_order"] = scatter_degree
        info["p_moment_num"] = (scatter_degree + 1) ** 2
        # Shape consistency: final == total groups, init == total groups,
        # last dim == MaterialNum * (ScatterDegree + 1)
        declared_degree = _scalar(h5, "Input/TransportControls/ScatterDegree")
        info["shape_consistent"] = (
            final_g == info["total_group_num"]
            and init_g == info["total_group_num"]
            and mat_moments == mat_num * (declared_degree + 1)
        )

        # 4. Mesh
        mesh_num = np.asarray(h5["Geometry/MeshNum"][()]).ravel()
        nx, ny, nz, n_cells = (int(v) for v in mesh_num)
        info["mesh_num"] = [nx, ny, nz, n_cells]
        info["grid_shape"] = [nx, ny, nz]

        mesh_size = h5["Geometry/MeshSize"]
        info["mesh_size_dtype"] = str(mesh_size.dtype)
        info["mesh_size_rank"] = mesh_size.ndim
        info["mesh_size_shape"] = tuple(mesh_size.shape)

        # Read only the six coordinate columns (3..8), streamed by chunk
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        chunk = 1 << 16
        for start in range(0, mesh_size.shape[0], chunk):
            block = mesh_size[start:start + chunk, 3:9]
            lo = np.minimum(lo, block[:, 0::2].min(axis=0))
            hi = np.maximum(hi, block[:, 1::2].max(axis=0))
        info["bounds"] = {
            "xmin": float(lo[0]), "xmax": float(hi[0]),
            "ymin": float(lo[1]), "ymax": float(hi[1]),
            "zmin": float(lo[2]), "zmax": float(hi[2]),
        }

        # Verify cell ordering is x-fastest: index == ix + iy*nx + iz*nx*ny
        coords = mesh_size[:, 3:9:2]
        ux = np.unique(np.round(coords[:, 0], 9))
        uy = np.unique(np.round(coords[:, 1], 9))
        uz = np.unique(np.round(coords[:, 2], 9))
        ix = np.searchsorted(ux, np.round(coords[:, 0], 9))
        iy = np.searchsorted(uy, np.round(coords[:, 1], 9))
        iz = np.searchsorted(uz, np.round(coords[:, 2], 9))
        linear = ix + iy * nx + iz * nx * ny
        info["cell_counts_match"] = [len(ux), len(uy), len(uz)] == [nx, ny, nz]
        info["x_fastest"] = bool(np.array_equal(linear, np.arange(n_cells)))

        # 5. First-collision source switch and array
        fc_method = _text(h5["Input/General/FCMethod"][()])
        info["fc_method"] = fc_method
        info["fc_enabled"] = fc_method.lower() in {"yes", "y", "true", "1"}

        sources = sorted(h5["Sources"].keys()) if "Sources" in h5 else []
        info["sources_datasets"] = sources
        info["sources_has_five"] = len(sources) == 5

        # 6. Material count (already read above)
        info["material_num"] = mat_num

        return info


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <handoff.hdf>", file=sys.stderr)
        return 2
    info = extract(Path(argv[1]))

    print(f"文件: {info['file']}")
    print(f"1. 总群数（中子+光子）: {info['total_group_num']} "
          f"(中子 {info['neu_group_num']} + 光子 {info['pho_group_num']})")
    print(f"2. SN阶数: {info['sn_order']} "
          f"(方向数 {info['direction_num']}, QuadSets {info['quad_sets_shape']})")
    print(f"3. P阶数: {info['p_order']} "
          f"(矩数 {info['p_moment_num']}); "
          f"ScatterXS dtype={info['scatter_xs_dtype']} "
          f"rank={info['scatter_xs_rank']} shape={info['scatter_xs_shape']} "
          f"形状自洽={info['shape_consistent']}")
    print(f"4. 网格数: {info['mesh_num'][3]} cells "
          f"(nx={info['mesh_num'][0]}, ny={info['mesh_num'][1]}, nz={info['mesh_num'][2]}); "
          f"MeshSize {info['mesh_size_shape']} {info['mesh_size_dtype']}; "
          f"x最快={info['x_fastest']} 维数匹配={info['cell_counts_match']}")
    b = info["bounds"]
    print(f"   范围: x[{b['xmin']:g}, {b['xmax']:g}] "
          f"y[{b['ymin']:g}, {b['ymax']:g}] "
          f"z[{b['zmin']:g}, {b['zmax']:g}]")
    print(f"5. 首次碰撞源开关 FCMethod: '{info['fc_method']}' "
          f"-> {'开启' if info['fc_enabled'] else '关闭'}")
    print(f"   首次碰撞源数组: Sources 下 {len(info['sources_datasets'])} 个 dataset "
          f"-> {'存在（5个）' if info['sources_has_five'] else '不完整'} "
          f"{info['sources_datasets']}")
    print(f"6. 材料数: {info['material_num']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
