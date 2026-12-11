"""Fit the registered RGB-D scene with gsplat's clone, split and prune strategy."""

import json
from math import cos, isfinite, pi
from time import monotonic

from gsplat import DefaultStrategy
import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.scene_coverage.train import sample_view
from server.twin_update.train_quality import DEVICE, RATES, objective, render, save_checkpoint


class BoundedDensity(DefaultStrategy):
    point_limit = 900000
    new_per_refinement = 6500

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        allowed = min(self.new_per_refinement, self.point_limit - len(params['means']))
        if allowed <= 0:
            return 0, 0
        grads = state['grad2d'] / state['count'].clamp_min(1)
        hot = torch.where(grads > self.grow_grad2d)[0]
        if len(hot) > allowed:
            order = torch.topk(grads[hot], allowed).indices
            keep = torch.zeros_like(grads, dtype=torch.bool)
            keep[hot[order]] = True
            state['grad2d'].masked_fill_(~keep, 0)
        return super()._grow_gs(params, optimizers, state, step)


def fit_adaptive(initial, baseline, new_views, steps, output, progress, *, smoke=False):
    output.mkdir()
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    params = {key: torch.nn.Parameter(value.to(DEVICE)) for key, value in initial.items()}
    optimizers = {key: torch.optim.Adam([value], lr=RATES[key], eps=1e-10) for key, value in params.items()}
    strategy = BoundedDensity(prune_opa=.005, grow_grad2d=1e-9 if smoke else .0002, grow_scale3d=.006,
                              prune_scale3d=.30, refine_start_iter=0 if smoke else 500,
                              refine_stop_iter=3 if smoke else min(15000, steps),
                              refine_every=1 if smoke else 150, reset_every=steps + 1, verbose=True)
    if smoke:
        strategy.new_per_refinement = 512
    span = torch.quantile(initial['means'], torch.tensor([.05, .95]), dim=0)
    scene_scale = max(1., float((span[1] - span[0]).max()) / 2.)
    state = strategy.initialize_state(scene_scale=scene_scale)
    # gsplat propagates per-splat tensors in strategy state through clone, split and prune.
    state['anchor'] = params['means'].detach().clone()
    strategy.check_sanity(params, optimizers)
    initial_count = len(params['means'])
    history = [dict(step=0, gaussians=initial_count)]
    started = monotonic()
    for step in range(1, steps + 1):
        selected = new_views if new_views and rng.random() < .25 else baseline
        frame, window, mask = sample_view(selected, rng)
        adaptive = step < strategy.refine_stop_iter
        if adaptive:
            rgbd, alpha, info = render(params, frame, window, return_info=True)
            strategy.step_pre_backward(params, optimizers, state, step, info)
        else:
            rgbd, alpha = render(params, frame, window)
        loss = objective(rgbd, alpha, frame, window, mask) + .09 * (params['means'] - state['anchor']).abs().mean()
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        schedule = .12 + .88 * .5 * (1 + cos(pi * step / steps))
        for key, optimizer in optimizers.items():
            optimizer.param_groups[0]['lr'] = RATES[key] * schedule
            optimizer.step()
        with torch.no_grad():
            params['scales'].clamp_(-9.5, .5)
            params['opacities'].clamp_(-12, 12)
        if adaptive:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        count = len(params['means'])
        if count == 0 or count > strategy.point_limit or len(state['anchor']) != count:
            raise RuntimeError('ADC produced inconsistent Gaussian indices or exceeded its point limit')
        if count != history[-1]['gaussians']:
            history.append(dict(step=step, gaussians=count))
        if step == 1 or step % 100 == 0 or step == steps:
            value = float(loss.detach())
            if not isfinite(value):
                raise ValueError(f'Non-finite adaptive 3DGS loss at iteration {step}')
            data = {'step': step, 'steps': steps, 'gaussians': count, 'loss': value,
                    'seconds': monotonic() - started, 'peak_vram_gib': torch.cuda.max_memory_allocated() / 1024**3}
            progress('running', 'RGB-D optimization with adaptive density', data)
            with (output / 'loss.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(data) + '\n')
        if step % 4000 == 0 and step != steps:
            save_checkpoint(output, 'recent_scene.pt', params, step)
    if smoke and len(history) == 1:
        raise RuntimeError('The ADC smoke test never changed the number of Gaussians')
    save_checkpoint(output, 'scene.pt', params, steps)
    return {'steps': steps, 'seconds': monotonic() - started, 'gaussians': count, 'initial_gaussians': initial_count,
            'density_history': history, 'checkpoint_sha256': sha256(output / 'scene.pt'),
            'strategy': {'refine_start': strategy.refine_start_iter, 'refine_stop': strategy.refine_stop_iter,
                         'refine_every': strategy.refine_every, 'scene_scale_m': scene_scale,
                         'grow_grad2d': strategy.grow_grad2d, 'prune_opa': strategy.prune_opa,
                         'point_limit': strategy.point_limit, 'opacity_reset': False}}
