import torch
from torch import autograd


class EWCContinualLearner:
    """
    Implementing the offline/Online-EWC continual learning approaches.
    """
    def __init__(self, ewc_lambda, gamma, online, fisher_n, EWC_task_count):
        """
        - EWC
        :param ewc_lambda: float, how strong to weigh EWC-loss ("regularisation strength
        :param gamma: float, (online EWC): decay-term for old tasks' contribution to quadratic term
        :param online: boolean, "online (true)" (=single quadratic term) or "offline (false)" (=quadratic term per task) EWC
        :param fisher_n: int, sample size for estimating FI-matrix (if "None", full pass over dataset)
        :param EWC_task_count: int, keeps track of number of quadratic loss terms (for "offline EWC")
        """
        # -EWC:
        self.ewc_lambda = ewc_lambda  # hyperparam: how strong to weigh EWC-loss ("regularisation strength")
        self.gamma = gamma  # hyperparam (online EWC): decay-term for old tasks' contribution to quadratic term
        self.online = online  # "online" (=single quadratic term) or "offline" (=quadratic term per task) EWC
        self.fisher_n = fisher_n  # sample size for estimating FI-matrix (if "None", full pass over dataset)
        self.EWC_task_count = EWC_task_count  # keeps track of number of quadratic loss terms (for "offline EWC")

    def estimate_fisher(self, x, y, shuffle=False):
        """
        After completing training on a task, estimate diagonal of Fisher Information matrix.
        """

        # Prepare <dict> to store estimated Fisher Information matrix
        est_fisher_info = {}

        # Set model to evaluation mode

        mode = self.training
        self.eval()

        indexes = torch.randperm(x.shape[0]) if shuffle else torch.arange(0, x.shape[0])
        x, y = x[indexes, :], y[indexes, :]

        x = x.to(self._device())
        y = y.to(self._device())
        output = self(x)
        # Estimate the FI-matrix for [self.fisher_n] batches of size 1
        loglikelihoods = torch.mean((output - y) ** 2, dim=1)
        # estimate the fisher information of the parameters.
        loglikelihood_grads = zip(
            *[
                autograd.grad(
                    l, self.parameters(), retain_graph=(i < len(loglikelihoods))
                )
                for i, l in enumerate(loglikelihoods, 1)
            ]
        )
        loglikelihood_grads = [torch.stack(gs) for gs in loglikelihood_grads]
        fisher_diagonals = [(g ** 2).mean(0) for g in loglikelihood_grads]
        param_names = [n.replace(".", "__") for n, p in self.named_parameters()]

        # Normalize by sample size used for estimation
        est_fisher_info = {n: f.detach() for n, f in zip(param_names, fisher_diagonals)}

        # Store new values in the network
        for n, p in self.named_parameters():
            if p.requires_grad:
                n = n.replace(".", "__")
                # -mode (=MAP parameter estimate)
                self.register_buffer(
                    "{}_EWC_prev_task{}".format(
                        n, "" if self.online else self.EWC_task_count + 1
                    ),
                    p.detach().clone(),
                )
                # -precision (approximated by diagonal Fisher Information matrix)
                if self.online and self.EWC_task_count == 1:
                    existing_values = getattr(self, "{}_EWC_estimated_fisher".format(n))
                    est_fisher_info[n] += self.gamma * existing_values
                self.register_buffer(
                    "{}_EWC_estimated_fisher{}".format(
                        n, "" if self.online else self.EWC_task_count + 1
                    ),
                    est_fisher_info[n],
                )

        # If "offline EWC", increase task-count (for "online EWC", set it to 1 to indicate EWC-loss can be calculated)
        self.EWC_task_count = 1 if self.online else self.EWC_task_count + 1

        # Set model back to its initial mode
        self.train(mode=mode)

    def ewc_loss(self):
        """
        Calculate EWC-loss.
        """
        if self.EWC_task_count > 0:
            losses = []
            # If "offline EWC", loop over all previous tasks (if "online EWC", [EWC_task_count]=1 so only 1 iteration)
            for task in range(1, self.EWC_task_count + 1):
                for n, p in self.named_parameters():
                    if p.requires_grad:
                        # Retrieve stored mode (MAP estimate) and precision (Fisher Information matrix)
                        n = n.replace(".", "__")
                        mean = getattr(
                            self,
                            "{}_EWC_prev_task{}".format(n, "" if self.online else task),
                        )
                        fisher = getattr(
                            self,
                            "{}_EWC_estimated_fisher{}".format(
                                n, "" if self.online else task
                            ),
                        )
                        # If "online EWC", apply decay-term to the running sum of the Fisher Information matrices
                        # fisher = self.gamma*fisher if self.online else fisher
                        # Calculate EWC-loss
                        losses.append((fisher * (p - mean) ** 2).sum())
            # Sum EWC-loss from all parameters (and from all tasks, if "offline EWC")
            return (1.0 / 2) * sum(losses)
        else:
            # EWC-loss is 0 if there are no stored mode and precision yet
            return torch.tensor(0.0, device=self._device())
