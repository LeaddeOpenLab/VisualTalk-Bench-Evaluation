import numpy as np
import pytest
from presentation_bench.lip.syncnet import summarize_sync


def test_sync_offset_and_zero_lag_separate():
    distances = np.tile([5., 4., 3., 1., 4.], (10, 1))
    scores = summarize_sync(distances, shift=2)
    assert scores['sync_d'] == 1
    assert scores['sync_c'] == 3
    assert scores['offset_frames'] == -1
    assert scores['offset_seconds'] == -.04
    assert scores['zero_offset_distance'] == 3


@pytest.mark.parametrize('d', [[], [[1, 2]], [[float('nan')]*31]])
def test_bad_sync_distances_rejected(d):
    with pytest.raises(ValueError): summarize_sync(d)




