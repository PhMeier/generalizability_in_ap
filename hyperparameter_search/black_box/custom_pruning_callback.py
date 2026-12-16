from transformers import TrainerCallback
import optuna


class OptunaPruningCallback(TrainerCallback):
    def __init__(self, trial):
        self.trial = trial

    def on_evaluate(self, args, state, control,
                    metrics=None, **kwargs):
        if metrics is None or "eval_f1" not in metrics:
            return control

        epoch = int(round(state.epoch))

        self.trial.report(
            float(metrics["eval_f1"]),
            step=epoch,
        )

        if self.trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial {self.trial.number} pruned at epoch {epoch}"
            )

        return control