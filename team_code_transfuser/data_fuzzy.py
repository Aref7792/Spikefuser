"""
Fuzzy (triangular membership) height encoding of the LiDAR for the spiking TransFuser.

CARLA_Data builds a 2-channel BEV histogram: points below / above z = -2.3 m (LiDAR frame, the road is at about -2.5 m).
CARLA_Data_Fuzzy replaces data['lidar'] by M channels: every point contributes the memberships of its height z to M
triangular fuzzy sets with evenly spaced centres c_1 .. c_M in [z_min, z_max] (half width = spacing; heights outside the
range belong to the edge sets). The memberships of a point sum to 1, so summed over the channels the histogram has the
same point counts as the original one. Same BEV grid and orientation as data.lidar_to_histogram_features.

config.fuzzy_lidar_mode:
  'counts' (default): integer point counts per height set. The fuzzy counts of a cell are rounded along the height axis with
             error diffusion (differences of the rounded cumulative sums), so the counts of a cell sum exactly to its number
             of points and a point split between two sets is counted once. Clipped at fuzzy_lidar_max_count (16). The model
             turns them into spike counts over the time steps (transfuser_fullsnn.rate_code of counts / T).
  'memberships': the summed memberships of the points of every cell and set (not rounded), clipped at fuzzy_lidar_max_count;
             the model feeds them as input currents to IF neurons (transfuser_fullsnn.if_encode, config.fuzzy_encoder 'if').
  'normalized': every channel clipped at 5 and divided by 5, as data.lidar_to_histogram_features (first version: with the
             rate code of 4 time steps, points split between two sets of a sparse cell got no spike at all).

Layouts (config.fuzzy_lidar_layout):
  'height' (default): M sets over [z_min, z_max] for all points.
  'two_bins': the two height bins of TransFuser (below / above z = -2.3 m) are kept and every bin is split into
             fuzzy_lidar_sets_per_bin (3) triangular sets over its own height range (fuzzy_lidar_below_range (-2.7, -2.3),
             fuzzy_lidar_above_range (-2.3, 0.5)). A point only has memberships in the sets of its own bin, so every bin keeps the
             point counts of the original histogram. Channels: [above sets, below sets] (the order of the original histogram).
             Integer counts are rounded with error diffusion within every bin.

Config: fuzzy_lidar_layout, fuzzy_lidar_sets (M, 8), fuzzy_lidar_z_min (-2.5), fuzzy_lidar_z_max (0.5), fuzzy_lidar_sets_per_bin (3),
fuzzy_lidar_below_range, fuzzy_lidar_above_range, fuzzy_lidar_mode, fuzzy_lidar_max_count.
"""

import numpy as np

import data_streaming  # wraps data.lidar_to_histogram_features to capture the aligned point cloud of CARLA_Data.__getitem__
from data import CARLA_Data


def triangular_memberships_np(values, centers):
    """ values (N,), centers (M,) evenly spaced -> (N, M) memberships, each row sums to 1 (values clamped to the range). """
    width = centers[1] - centers[0]
    v = np.clip(values, centers[0], centers[-1])[:, None]
    return np.maximum(0.0, 1.0 - np.abs(v - centers[None, :]) / width)


class FuzzyHeightEncoder(object):
    GRID = 256
    PIXELS_PER_METER = 8
    HIST_MAX_PER_PIXEL = 5

    GROUND_Z = -2.3   # split of the two bins of data.lidar_to_histogram_features (below: z <= -2.3)

    def __init__(self, num_sets=8, z_min=-2.5, z_max=0.5, mode='counts', max_count=16, layout='height', sets_per_bin=3,
                 below_range=(-2.7, -2.3), above_range=(-2.3, 0.5)):
        assert mode in ('counts', 'memberships', 'normalized'), mode
        assert layout in ('height', 'two_bins'), layout
        self.mode, self.max_count, self.layout = mode, max_count, layout
        if layout == 'height':
            self.groups = [(None, np.linspace(z_min, z_max, num_sets))]
        else:   # [above, below] as the original histogram
            self.groups = [('above', np.linspace(above_range[0], above_range[1], sets_per_bin)),
                           ('below', np.linspace(below_range[0], below_range[1], sets_per_bin))]
        self.centers = np.concatenate([c for _, c in self.groups])
        self.num_channels = len(self.centers)
        n = self.GRID
        self.xbins = np.linspace(-n / self.PIXELS_PER_METER / 2, n / self.PIXELS_PER_METER / 2, n + 1)
        self.ybins = np.linspace(-n / self.PIXELS_PER_METER, 0, n + 1)

    def _bin(self, values, edges):
        index = np.searchsorted(edges, values, side='right') - 1
        index[values == edges[-1]] = len(edges) - 2
        index[(values < edges[0]) | (values > edges[-1])] = -1
        return index

    def counts(self, lidar):
        """ (N, >=3) point cloud in the frame of data.lidar_to_histogram_features -> (M, H, W) fuzzy point counts (not clipped). """
        n, M = self.GRID, len(self.centers)
        ix = self._bin(lidar[:, 0], self.xbins)
        iy = self._bin(lidar[:, 1], self.ybins)
        valid = (ix >= 0) & (iy >= 0)
        ix, iy, z = ix[valid], iy[valid], lidar[valid, 2]
        row, col = iy, n - 1 - ix                                  # orientation of data.lidar_to_histogram_features
        cell = row * n + col
        out = np.zeros((M, n * n), dtype=np.float64)
        channel = 0
        for name, centers in self.groups:
            select = np.ones(len(z), dtype=bool) if name is None else ((z <= self.GROUND_Z) if name == 'below' else (z > self.GROUND_Z))
            mu = triangular_memberships_np(z[select], centers)     # (N_group, sets of the group)
            for m in range(len(centers)):
                out[channel + m] = np.bincount(cell[select], weights=mu[:, m], minlength=n * n)
            channel += len(centers)
        return out.reshape(M, n, n)

    def integer_counts(self, lidar):
        """ (M, H, W) integer counts: error diffusion along the height sets of every group (bin), so the counts of a group sum
        exactly to its number of points in the cell. """
        counts, out, channel = self.counts(lidar), [], 0
        for _, centers in self.groups:
            cumulative = np.floor(np.cumsum(counts[channel:channel + len(centers)], axis=0) + 0.5)
            out.append(np.diff(cumulative, axis=0, prepend=0.0))
            channel += len(centers)
        return np.concatenate(out, axis=0)

    def __call__(self, lidar):
        if self.mode == 'normalized':
            return (np.minimum(self.counts(lidar), self.HIST_MAX_PER_PIXEL) / self.HIST_MAX_PER_PIXEL).astype(np.float32)
        if self.mode == 'memberships':
            return np.minimum(self.counts(lidar), self.max_count).astype(np.float32)
        return np.minimum(self.integer_counts(lidar), self.max_count).astype(np.float32)


class CARLA_Data_Fuzzy(CARLA_Data):
    """ CARLA_Data with data['lidar'] = fuzzy height histogram (M, 256, 256). Everything else is unchanged. """

    def __init__(self, root, config, shared_dict=None):
        super().__init__(root, config, shared_dict=shared_dict)
        assert config.lidar_seq_len == 1 and not config.use_point_pillars
        self.fuzzy_encoder = FuzzyHeightEncoder(getattr(config, 'fuzzy_lidar_sets', 8), getattr(config, 'fuzzy_lidar_z_min', -2.5),
                                                getattr(config, 'fuzzy_lidar_z_max', 0.5), getattr(config, 'fuzzy_lidar_mode', 'counts'),
                                                getattr(config, 'fuzzy_lidar_max_count', 16), getattr(config, 'fuzzy_lidar_layout', 'height'),
                                                getattr(config, 'fuzzy_lidar_sets_per_bin', 3),
                                                tuple(getattr(config, 'fuzzy_lidar_below_range', (-2.7, -2.3))),
                                                tuple(getattr(config, 'fuzzy_lidar_above_range', (-2.3, 0.5))))

    def __getitem__(self, index):
        data_streaming._captured_point_clouds = []
        try:
            data = super().__getitem__(index)
            assert len(data_streaming._captured_point_clouds) == 1
            point_cloud = data_streaming._captured_point_clouds[0]
        finally:
            data_streaming._captured_point_clouds = None
        data['lidar'] = self.fuzzy_encoder(point_cloud)
        return data
