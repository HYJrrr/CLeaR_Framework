import torch


class SIContinualLearner:

    def __init__(self, si_c, epsilon):
        self.si_c = si_c
        self.epsilon = epsilon

    def update_omega(self, W, epsilon):
        for n, p in self.named_parameters():
            if p.requires_grad:
                n = n.replace(".", "__")
                p_prev = getattr(self, f"{n}_SI_prev_task")
                p_change = p.detach().clone() - p_prev
                omega_add = W[n] / (p_change**2 + epsilon)
                try:
                    omega = getattr(self, f"{n}_SI_omega")
                except AttributeError:
                    omega = p.detach().clone().zero_()
                omega_new = omega + omega_add

                self.register_buffer(f"{n}_SI_prev_task", p.detach().clone())
                self.register_buffer(f"{n}_SI_omega", omega_new)

    def surrogate_loss(self):
        try:
            losses = []
            for n, p in self.named_parameters():
                if p.requires_grad:
                    n = n.replace(".", "__")
                    prev = getattr(self, f"{n}_SI_prev_task")
                    omega = getattr(self, f"{n}_SI_omega")
                    losses.append((omega * (p - prev) ** 2).sum())
            return sum(losses)
        except AttributeError:
            return torch.tensor(0.0, device=self._device())
