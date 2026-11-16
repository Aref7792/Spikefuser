"""
Data loader of the streaming spiking TransFuser (stage 1).

Every LiDAR sweep is cut into K azimuth wedges over the front 180 degrees (the area covered by the 256 x 256 BEV grid,
32 m to the front and 16 m to each side). Time step k of the network receives only the points of wedge k:

    lidar_stream: (K, 5, 256, 256)
        channel 0  above: point histogram of wedge k above the ground (z > -2.3 m), clipped at 5 points, / 5
        channel 1  below: point histogram of wedge k at or below the ground
        channel 2  mask:   1 for the cells of wedge k (the area swept at this step)
        channel 3  age:    (k - j) / (K - 1) for the cells of an already swept wedge j <= k, 0 otherwise
        channel 4  unseen: 1 for the cells of wedges j > k (not swept yet)

Channels 0-1 are the histogram features of data.py (same bins, clipping and orientation), restricted to one wedge. The
cells are assigned to the wedges by the azimuth of their centers, the points by the cell they fall into, so the wedges
partition the grid and the sum of the per-wedge counts is exactly the histogram of the full sweep.

The order of the wedges is a sweep order chosen here (stream_wedge_direction): the stored sweeps have no per-point
timestamps, so the wedges are an angular, not a temporal, slicing of the recorded data.
"""

import numpy as np

import data as _data
from data import CARLA_Data


# CARLA_Data.__getitem__ converts the aligned (and augmented) point cloud with data.lidar_to_histogram_features. The
# wrapper below hands that point cloud to the streaming dataset. It returns the same histogram as the original function
# and only records the point cloud while CARLA_Data_Streaming.__getitem__ runs.
_captured_point_clouds = None
_lidar_to_histogram_features = getattr(_data.lidar_to_histogram_features, '_original', _data.lidar_to_histogram_features)


def _capturing_lidar_to_histogram_features(lidar):
    if _captured_point_clouds is not None:
        _captured_point_clouds.append(lidar)
    return _lidar_to_histogram_features(lidar)


_capturing_lidar_to_histogram_features._original = _lidar_to_histogram_features
_data.lidar_to_histogram_features = _capturing_lidar_to_histogram_features


class WedgeEncoder(object):
    """ Builds the (K, 5, H, W) streaming input of one point cloud (coordinates as in data.lidar_to_histogram_features). """
    GRID = 256
    PIXELS_PER_METER = 8
    HIST_MAX_PER_PIXEL = 5
    GROUND_Z = -2.3

    def __init__(self, num_wedges=8, direction='left_to_right'):
        assert direction in ('left_to_right', 'right_to_left'), direction
        self.num_wedges = K = num_wedges
        n = self.GRID
        # Cell centers in the BEV image: row 0 is 32 m in front of the LiDAR (bottom edge, center), columns from left to right.
        rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        forward = (n - rows - 0.5) / self.PIXELS_PER_METER
        right = (cols + 0.5 - n / 2) / self.PIXELS_PER_METER
        azimuth = np.arctan2(forward, -right) # 0 at the left edge of the image, pi at the right edge
        if direction == 'right_to_left':
            azimuth = np.pi - azimuth
        self.wedge_map = np.minimum((azimuth / (np.pi / K)).astype(np.int64), K - 1) # (H, W)

        steps = np.arange(K)[:, None, None]
        wedge = self.wedge_map[None]
        mask = (wedge == steps)
        age = np.where(wedge <= steps, (steps - wedge) / max(K - 1, 1), 0.0)
        unseen = (wedge > steps)
        self.geometry = np.stack([mask, age, unseen], axis=1).astype(np.float32) # (K, 3, H, W), the same for every sample

        x_meters_max = n / self.PIXELS_PER_METER / 2
        y_meters_max = n / self.PIXELS_PER_METER
        self.xbins = np.linspace(-x_meters_max, x_meters_max, n + 1)
        self.ybins = np.linspace(-y_meters_max, 0, n + 1)

    def _bin(self, values, edges):
        # Same binning as np.histogramdd: half-open bins, the last bin includes the right edge. Returns -1 outside.
        index = np.searchsorted(edges, values, side='right') - 1
        index[values == edges[-1]] = len(edges) - 2
        index[(values < edges[0]) | (values > edges[-1])] = -1
        return index

    def histograms(self, lidar):
        """ Point cloud (N, >=3) in the frame of data.lidar_to_histogram_features -> (K, 2, H, W) clipped histograms. """
        n, K = self.GRID, self.num_wedges
        ix = self._bin(lidar[:, 0], self.xbins)
        iy = self._bin(lidar[:, 1], self.ybins)
        valid = (ix >= 0) & (iy >= 0)
        ix, iy = ix[valid], iy[valid]
        below = (lidar[valid, 2] <= self.GROUND_Z).astype(np.int64)
        # data.lidar_to_histogram_features builds the histogram over (x, y) and rotates it by -90 degrees:
        # image row = y bin, image column = n - 1 - x bin
        row, col = iy, n - 1 - ix
        wedge = self.wedge_map[row, col]
        flat = ((wedge * 2 + below) * n + row) * n + col
        counts = np.bincount(flat, minlength=K * 2 * n * n).reshape(K, 2, n, n)
        return np.minimum(counts, self.HIST_MAX_PER_PIXEL).astype(np.float32) / self.HIST_MAX_PER_PIXEL

    def __call__(self, lidar):
        return np.concatenate([self.histograms(lidar), self.geometry], axis=1) # (K, 5, H, W)


class CARLA_Data_Streaming(CARLA_Data):
    """ CARLA_Data with the streaming LiDAR input: data['lidar_stream'] (K, 5, 256, 256). All other entries are the ones
    of CARLA_Data (data['lidar'] is the 2-channel histogram of the full sweep). Uses the LiDAR of the current frame
    (config.lidar_seq_len = 1), after the alignment and rotation augmentation of CARLA_Data. """

    def __init__(self, root, config, shared_dict=None):
        super().__init__(root, config, shared_dict=shared_dict)
        assert config.lidar_seq_len == 1 and not config.use_point_pillars, 'streaming input: one LiDAR sweep, no point pillars'
        self.wedge_encoder = WedgeEncoder(getattr(config, 'stream_num_wedges', 8),
                                          getattr(config, 'stream_wedge_direction', 'left_to_right'))

    def __getitem__(self, index):
        global _captured_point_clouds
        _captured_point_clouds = []
        try:
            data = super().__getitem__(index)
            assert len(_captured_point_clouds) == 1, len(_captured_point_clouds)
            point_cloud = _captured_point_clouds[0]
        finally:
            _captured_point_clouds = None
        data['lidar_stream'] = self.wedge_encoder(point_cloud)
        return data
