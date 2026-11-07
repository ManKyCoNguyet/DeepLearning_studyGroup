"""P01 — Early stopping utility. Owner: Phuong."""
class EarlyStopping:
    """Stop after `patience` consecutive non-improving validation checks."""
    def __init__(self, patience=10, min_delta=0.0, mode="min"):
        if patience < 1 or mode not in {"min", "max"}:
            raise ValueError("patience >= 1 and mode in {'min','max'} required")
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best, self.bad_epochs = None, 0

    def step(self, value):
        """Update with a validation scalar; return True when stopping is due."""
        improved = (self.best is None or
                    (value < self.best - self.min_delta if self.mode == "min"
                     else value > self.best + self.min_delta))
        if improved:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience
