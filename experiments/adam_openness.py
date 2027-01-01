"""Does a small weight on a loss make a small step? Under Adam, no.

Needs only PyTorch. A linear classifier copies fixed labels, with the copying loss
multiplied by ``w``.

    python experiments/adam_openness.py
"""
import torch
import torch.nn.functional as F

CASES = {
    "SGD, w on the loss": dict(optimizer=torch.optim.SGD),
    "Adam, w on the loss": dict(),
    "Adam, w on the learning rate": dict(scale_lr=True),
    "Adam, second loss stepped separately": dict(other="apart"),
    "Adam, second loss added before the step": dict(other="summed"),
}


def copy(w: float, steps: int, optimizer=torch.optim.Adam, scale_lr: bool = False, other: str = "none") -> tuple:
    """Return (distance the weights moved, how far the copying loss fell).

    ``other`` adds an unweighted loss with different labels, as PPO does for an agent.
    """
    torch.manual_seed(0)
    x, y, z = torch.randn(256, 10), torch.randint(4, (256,)), torch.randint(4, (256,))
    model = torch.nn.Linear(10, 4)
    start = model.weight.detach().clone()
    first = F.cross_entropy(model(x), y).item()
    opt = optimizer(model.parameters(), lr=1e-3 * (w if scale_lr else 1))

    def step(loss):
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(steps):
        loss = F.cross_entropy(model(x), y) * (1 if scale_lr else w)
        if other == "summed":
            loss = loss + F.cross_entropy(model(x), z)
        step(loss)
        if other == "apart":
            step(F.cross_entropy(model(x), z))
    return (model.weight.detach() - start).norm().item(), first - F.cross_entropy(model(x), y).item()


def main() -> None:
    print(f"{'':41}{'steps':>5} | {'distance moved':^26} | {'copying loss fell by':^24}")
    print(f"{'':46} |{'w=0.05':>10}{'w=1':>10}{'ratio':>7} |{'w=0.05':>12}{'w=1':>12}")
    for name, case in CASES.items():
        for steps in (1, 500):
            (d0, l0), (d1, l1) = (copy(w, steps, **case) for w in (0.05, 1.0))
            print(f"{name:41}{steps:5} |{d0:10.5f}{d1:10.5f}{d1 / d0:7.2f} |{l0:12.5f}{l1:12.5f}")


if __name__ == "__main__":
    main()
