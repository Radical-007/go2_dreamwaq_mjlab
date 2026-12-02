"""Single source for DreamWaQ geometry, terrain identification and scan sampling."""
from dataclasses import dataclass, replace
import math
import torch
from mjlab.terrains.heightfield_terrains import HfRandomUniformTerrainCfg, HfPyramidSlopedTerrainCfg
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg, BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

TERRAIN_SIZE = (8.0, 8.0)
_MAX_SLOPE = math.tan(math.radians(12.0))
_TERRAIN_COLUMNS = 8

@dataclass(kw_only=True)
class CurriculumRandomUniformTerrainCfg(HfRandomUniformTerrainCfg):
  """Increase roughness amplitude with difficulty (the upstream class ignores it)."""

  initial_amplitude: float = 0.01

  def function(self, difficulty, spec, rng):
    amplitude = self.initial_amplitude + difficulty * (
      max(abs(v) for v in self.noise_range) - self.initial_amplitude
    )
    # Symmetric roughness, retaining the upstream interpolation and quantization.
    cfg = replace(self, noise_range=(-amplitude, amplitude))
    return HfRandomUniformTerrainCfg.function(cfg, difficulty, spec, rng)


def terrain_names(env) -> tuple[str, ...]:
  generator = env.scene.terrain.cfg.terrain_generator
  return tuple(generator.sub_terrains)


def terrain_masks(env) -> dict[str, torch.Tensor]:
  """Resolve columns using the generator's proportion rule, including Flat grids."""
  terrain = env.scene.terrain
  generator = terrain.cfg.terrain_generator
  names = tuple(generator.sub_terrains)
  weights = torch.tensor(
    [cfg.proportion for cfg in generator.sub_terrains.values()], device=env.device
  )
  edges = weights.cumsum(0) / weights.sum()
  columns = terrain.terrain_types.float() / generator.num_cols + 0.001
  family = torch.searchsorted(edges, columns, right=True).clamp_max(len(names) - 1)
  return {name: family == i for i, name in enumerate(names)}


def sample_ground(env, positions: torch.Tensor, sensor_name: str = "terrain_scan"):
  """Nearest valid scan hit at each query XY; returns heights, normals and validity.

  The existing 0.1 m scan is used, without altering the 225/238 observation API.
  Queries over 0.2 m from a valid hit are masked instead of using world zero.
  """
  data = env.scene[sensor_name].data
  distances = torch.sum(
    (positions[..., None, :2] - data.hit_pos_w[:, None, :, :2]) ** 2, dim=-1
  )
  valid_hits = (data.distances >= 0) & torch.isfinite(data.hit_pos_w).all(-1)
  distances = distances.masked_fill(~valid_hits[:, None, :], float("inf"))
  nearest_distance, indices = distances.min(dim=-1)
  height = data.hit_pos_w[..., 2].gather(1, indices)
  normals = data.normals_w.gather(1, indices[..., None].expand(-1, -1, 3))
  valid = (nearest_distance <= 0.2**2) & torch.isfinite(height)
  return torch.where(valid, height, torch.zeros_like(height)), normals, valid


def make_dreamwaq_terrain_generator_cfg() -> TerrainGeneratorCfg:
  """Build the DreamWaQ terrain generator without mutating global presets.

  Eight columns give two columns to each stair direction and one to each other type.
  """

  sub_terrains = {
    "flat": BoxFlatTerrainCfg(proportion=1.0, size=TERRAIN_SIZE),
    "random_rough": CurriculumRandomUniformTerrainCfg(
      proportion=1.0,
      size=TERRAIN_SIZE,
      noise_range=(-0.04, 0.04),
      noise_step=0.005,
      downsampled_scale=0.2,
      horizontal_scale=0.1,
      vertical_scale=0.005,
      base_thickness_ratio=1.0,
      border_width=0.25,
    ),
    "pyramid_stairs": BoxPyramidStairsTerrainCfg(
      proportion=2.0,
      size=TERRAIN_SIZE,
      border_width=1.0,
      step_height_range=(0.03, 0.10),
      step_width=0.30,
      platform_width=3.0,
      holes=False,
    ),
    "pyramid_stairs_inv": BoxInvertedPyramidStairsTerrainCfg(
      proportion=2.0,
      size=TERRAIN_SIZE,
      border_width=1.0,
      step_height_range=(0.03, 0.10),
      step_width=0.30,
      platform_width=3.0,
      holes=False,
    ),
    "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
      proportion=1.0,
      size=TERRAIN_SIZE,
      slope_range=(0.0, _MAX_SLOPE),
      platform_width=2.0,
      inverted=False,
      border_width=0.25,
      horizontal_scale=0.1,
      vertical_scale=0.005,
      base_thickness_ratio=1.0,
    ),
    "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
      proportion=1.0,
      size=TERRAIN_SIZE,
      slope_range=(0.0, _MAX_SLOPE),
      platform_width=2.0,
      inverted=True,
      border_width=0.25,
      horizontal_scale=0.1,
      vertical_scale=0.005,
      base_thickness_ratio=1.0,
    ),
  }

  return TerrainGeneratorCfg(
    seed=None,
    border_height=1.0,
    color_scheme="height",
    add_lights=True,
    curriculum=True,
    size=TERRAIN_SIZE,
    border_width=20.0,
    num_rows=5,
    num_cols=_TERRAIN_COLUMNS,
    difficulty_range=(0.0, 1.0),
    sub_terrains=sub_terrains,
  )
