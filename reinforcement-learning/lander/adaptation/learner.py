"""Capture a PPO epoch on CUDA. The same order and hyperparameters for both arms."""

import effects
import torch
from worlds import BLOCK, GPU

import lander_ppo as ll
import lander_return as old


class Learner:
    def __init__(self, adjusted):
        self.adjusted = adjusted
        actor, critic = old.initial("scratch", 47, GPU)
        self.pilot = old.Pilot(actor, critic, 47, GPU)
        self.actor = actor
        self.lr = torch.tensor(0.0007, device=GPU)
        self.opt = torch.optim.Adam(
            self.pilot.params, lr=self.lr, fused=True, capturable=True, eps=1e-5
        )
        self.order = torch.arange(BLOCK, device=GPU)
        self.states = torch.zeros(BLOCK, 8, device=GPU)
        self.act = torch.zeros(BLOCK, dtype=torch.long, device=GPU)
        self.old = torch.full((BLOCK,), -1.3863, device=GPU)
        self.adv = torch.zeros(BLOCK, device=GPU)
        self.ret = torch.zeros_like(self.adv)
        self.prior = torch.full((BLOCK, 4), 0.25, device=GPU)
        self.adjust = torch.zeros_like(self.prior)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.epoch()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.epoch()
        if adjusted:
            effects.contrasts(self.states, self.act, self.prior, self.adv, self.states)

    def reset(self, seed, weights=None):
        a, c = old.initial("scratch", seed, GPU)
        self.actor.load_state_dict(a.state_dict() if weights is None else weights)
        self.pilot.critic.load_state_dict(c.state_dict())
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        self.pilot.draw.manual_seed(134100 + seed)
        self.pilot.shuffle.manual_seed(134600 + seed)

    def epoch(self):
        for idx in self.order.split(256):
            x = self.states[idx]
            logp = self.actor(x).log_softmax(1)
            pi = effects.objective(
                logp,
                self.act[idx],
                self.old[idx],
                self.adv[idx],
                self.adjust[idx] if self.adjusted else None,
                self.prior[idx] if self.adjusted else None,
            )
            value = (self.pilot.critic(x).flatten() - self.ret[idx]).square().mean()
            loss = pi + 0.5 * value + 0.006 * (logp.exp() * logp).sum(1).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pilot.params, 0.5)
            self.opt.step()

    @torch.no_grad()
    def update(self, batch, after, n):
        x, act, lp, adv, ret = batch
        self.states.copy_(x)
        self.act.copy_(act)
        self.old.copy_(lp)
        self.adv.copy_((adv - adv.mean()) / (adv.std() + 1.0e-8))
        self.ret.copy_(ret)
        fit = None
        if self.adjusted:
            self.prior.copy_(self.actor(x).softmax(1))
            q, fit = effects.contrasts(x, act, self.prior, self.adv, after)
            self.adjust.copy_(q)
        self.lr.fill_(0.0007 * (1 - 0.75 * n * BLOCK / ll.BUDGET))
        for _ in range(6):
            self.order.copy_(
                torch.randperm(BLOCK, device=GPU, generator=self.pilot.shuffle)
            )
            self.graph.replay()
        return fit
