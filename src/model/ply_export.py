from pathlib import Path

import numpy as np
import torch
from einops import einsum, rearrange, repeat
from jaxtyping import Float
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R
from torch import Tensor
from math import factorial, isqrt, pi, sqrt
from scipy.special import lpmv


def _real_sh_band(degree: int, directions: np.ndarray) -> np.ndarray:
    """3DGS/gsplat basis, ordered by m=-l,...,l (Condon--Shortley phase)."""
    z = np.clip(directions[:, 2], -1.0, 1.0)
    phi = np.arctan2(directions[:, 1], directions[:, 0])
    values = []
    for m in range(-degree, degree + 1):
        order = abs(m)
        norm = sqrt(
            (2 * degree + 1) / (4 * pi)
            * factorial(degree - order) / factorial(degree + order)
        )
        value = norm * lpmv(order, degree, z)
        if m < 0:
            value = sqrt(2) * value * np.sin(order * phi)
        elif m > 0:
            value = sqrt(2) * value * np.cos(order * phi)
        values.append(value)
    return np.stack(values, axis=-1)


def rotate_sh(harmonics: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Return coefficients for x_new = rotation @ x_old.

    Input is (..., RGB, (degree+1)**2). The resulting function satisfies
    f_new(rotation @ direction) == f_old(direction). Each band is transformed
    independently using exact spherical quadrature, with no per-Gaussian fitting.
    This preserves DC and supports the degree 0--4 range used by gsplat.
    """
    count = harmonics.shape[-1]
    degree = isqrt(count) - 1
    if count != (degree + 1) ** 2 or not 0 <= degree <= 4:
        raise ValueError(f"Expected SH coefficient count 1, 4, 9, 16, or 25; got {count}.")
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=1e-5
    ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError("SH rotation must be a proper orthogonal 3x3 matrix.")
    result = harmonics.copy()
    if degree == 0:
        return result

    # Gauss-Legendre in cos(theta), uniform in phi: integrates products of
    # degree <= degree SH exactly. Float64 avoids drift in the small matrices.
    z, weights = np.polynomial.legendre.leggauss(degree + 1)
    num_phi = 2 * degree + 1
    phi = np.arange(num_phi) * (2 * pi / num_phi)
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    radius = np.sqrt(1 - zz * zz)
    directions = np.stack(
        (radius * np.cos(pp), radius * np.sin(pp), zz), axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(weights, num_phi) * (2 * pi / num_phi)
    # Row-vector form of direction_old = rotation.T @ direction_new.
    old_directions = directions @ rotation
    for band in range(1, degree + 1):
        basis_new = _real_sh_band(band, directions)
        basis_old = _real_sh_band(band, old_directions)
        transform = basis_new.T @ (weights[:, None] * basis_old)
        start, end = band * band, (band + 1) ** 2
        result[..., start:end] = harmonics[..., start:end] @ transform.T
    return result


def construct_list_of_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attributes.append(f"f_dc_{i}")
    for i in range(num_rest):
        attributes.append(f"f_rest_{i}")
    attributes.append("opacity")
    for i in range(3):
        attributes.append(f"scale_{i}")
    for i in range(4):
        attributes.append(f"rot_{i}")
    return attributes


def export_ply(
    extrinsics: Float[Tensor, "4 4"],
    means: Float[Tensor, "gaussian 3"],
    scales: Float[Tensor, "gaussian 3"],
    rotations: Float[Tensor, "gaussian 4"],
    harmonics: Float[Tensor, "gaussian 3 d_sh"],
    opacities: Float[Tensor, " gaussian"],
    path: Path,
):

    view_rotation = extrinsics[:3, :3].inverse()
    # Apply the rotation to the means (Gaussian positions).
    means = einsum(view_rotation, means, "i j, ... j -> ... i")

    # Apply the rotation to the Gaussian rotations.
    rotations = R.from_quat(rotations.detach().cpu().numpy()).as_matrix()
    rotations = view_rotation.detach().cpu().numpy() @ rotations
    rotations = R.from_matrix(rotations).as_quat()
    x, y, z, w = rearrange(rotations, "g xyzw -> xyzw g")
    rotations = np.stack((w, x, y, z), axis=-1)

    # gsplat evaluates SH in world coordinates. Apply the same frame rotation
    # as the positions, preserving the direction-dependent appearance.
    harmonics = rotate_sh(
        harmonics.detach().cpu().numpy(),
        view_rotation.detach().cpu().numpy(),
    )
    # Standard 3DGS PLY stores DC separately, then channel-major higher bands:
    # R[1:], G[1:], B[1:].
    harmonics_dc = harmonics[..., 0]
    harmonics_rest = harmonics[..., 1:].reshape(harmonics.shape[0], -1)

    dtype_full = [
        (attribute, "f4")
        for attribute in construct_list_of_attributes(harmonics_rest.shape[-1])
    ]
    elements = np.empty(means.shape[0], dtype=dtype_full)
    attributes = (
        means.detach().cpu().numpy(),
        torch.zeros_like(means).detach().cpu().numpy(),
        harmonics_dc,
        harmonics_rest,
        torch.logit(opacities[..., None]).detach().cpu().numpy(),
        scales.log().detach().cpu().numpy(),
        rotations,
    )
    attributes = np.concatenate(attributes, axis=1)
    elements[:] = list(map(tuple, attributes))
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
    

def save_gaussian_ply(gaussians, example, save_path, image_shape):

    v = example["context"]["extrinsics"].shape[1]
    h, w = image_shape

    # Flatten (v, h, w, spp) back to one row per Gaussian, preserving the
    # row-major order used by the model output.
    def per_view(element):
        element = rearrange(
            element, "() (v h w spp) ... -> (h w spp v) ...", v=v, h=h, w=w
        )
        return element[None]

    # convert the rotations from camera space to world space as required
    cam_rotations = per_view(gaussians.rotations)[0]
    c2w_mat = repeat(
        example["context"]["extrinsics"][0, :, :3, :3],
        "v a b -> h w spp v a b",
        h=h,
        w=w,
        spp=1,
    )
    c2w_mat = rearrange(c2w_mat, "h w spp v a b -> (h w spp v) a b")

    cam_rotations_np = R.from_quat(
        cam_rotations.detach().cpu().numpy()
    ).as_matrix()
    world_mat = c2w_mat.detach().cpu().numpy() @ cam_rotations_np
    world_rotations = R.from_matrix(world_mat).as_quat()
    world_rotations = torch.from_numpy(world_rotations).to(
        gaussians.scales
    )

    export_ply(
        example["context"]["extrinsics"][0, 0],
        per_view(gaussians.means)[0],
        per_view(gaussians.scales)[0],
        world_rotations,
        per_view(gaussians.harmonics)[0],
        per_view(gaussians.opacities)[0],
        save_path,
    )


