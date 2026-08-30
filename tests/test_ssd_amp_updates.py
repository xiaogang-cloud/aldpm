"""Small CPU tensor tests of real GradScaler behavior; no dataset training."""
from copy import deepcopy

import pytest
import torch

from model_library.tools.train_ssd import optimizer_update


def setup_update(enabled=True):
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .9 ** step)
    scaler = torch.amp.GradScaler('cpu', enabled=enabled, init_scale=1024)
    return model, optimizer, scheduler, scaler


def backward(model, scaler):
    scaler.scale(model(torch.ones(2, 2)).square().mean()).backward()


def test_overflow_skips_weights_optimizer_scheduler_then_recovers():
    model, optimizer, scheduler, scaler = setup_update()
    backward(model, scaler)
    result = optimizer_update(model, optimizer, scheduler, scaler, 10)
    assert result['updated']
    before = deepcopy(model.state_dict())
    before_step = optimizer.state[model.weight]['step'].clone()
    before_scheduler = deepcopy(scheduler.state_dict())
    backward(model, scaler)
    model.weight.grad[0, 0] = float('inf')
    result = optimizer_update(model, optimizer, scheduler, scaler, 10)
    assert not result['updated'] and result['scale_after'] == result['scale_before'] / 2
    assert torch.equal(model.weight, before['weight'])
    assert torch.equal(optimizer.state[model.weight]['step'], before_step)
    assert scheduler.state_dict() == before_scheduler
    assert model.weight.grad is None
    backward(model, scaler)
    result = optimizer_update(model, optimizer, scheduler, scaler, 10)
    assert result['updated'] and result['grad_norm'] > 0
    assert not torch.equal(model.weight, before['weight'])
    assert scheduler.last_epoch == before_scheduler['last_epoch'] + 1


def test_nonamp_nonfinite_fails_without_weight_update():
    model, optimizer, scheduler, scaler = setup_update(enabled=False)
    before = model.weight.detach().clone()
    backward(model, scaler)
    model.weight.grad[0, 0] = float('nan')
    with pytest.raises(RuntimeError, match='AMP disabled'):
        optimizer_update(model, optimizer, scheduler, scaler, 10)
    assert torch.equal(model.weight, before)


def test_norm_overflow_with_finite_elements_is_not_silently_clipped():
    model, optimizer, scheduler, scaler = setup_update(enabled=False)
    backward(model, scaler)
    model.weight.grad.fill_(1e30)
    with pytest.raises(RuntimeError, match='non-finite'):
        optimizer_update(model, optimizer, scheduler, scaler, 10)


def test_accumulation_uses_one_scale_and_one_successful_update():
    model, optimizer, scheduler, scaler = setup_update()
    initial_scale = scaler.get_scale()
    before = model.weight.detach().clone()
    for _ in range(4):
        scaler.scale(model(torch.ones(2, 2)).square().mean() / 4).backward()
        assert scaler.get_scale() == initial_scale
        assert torch.equal(model.weight, before)
    result = optimizer_update(model, optimizer, scheduler, scaler, 10)
    assert result['updated'] and optimizer.state[model.weight]['step'].item() == 1
    restored = torch.amp.GradScaler('cpu')
    restored.load_state_dict(scaler.state_dict())
    assert restored.state_dict() == scaler.state_dict()
