"""Ordering, remainder, and worker error propagation protect validation identity."""
import pytest
from model_library.vision_eval.batching import ordered_batches


@pytest.mark.parametrize('workers',[0,1,4])
@pytest.mark.parametrize('size',[1,4,16])
def test_every_image_in_original_order_including_tail(workers,size):
    batches=list(ordered_batches(range(11),lambda i:(i,i*i),size,workers))
    assert [x for batch in batches for x in batch]==[(i,i*i) for i in range(11)]
    assert all(0<len(b)<=size for b in batches)


def test_failed_image_is_not_silently_skipped():
    def load(i):
        if i==5: raise RuntimeError('corrupt image')
        return i
    with pytest.raises(RuntimeError,match='corrupt image'):
        list(ordered_batches(range(12),load,4,3))
