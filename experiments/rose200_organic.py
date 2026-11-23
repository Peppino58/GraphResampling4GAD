"""Reproduce the historical organic static-ROSE control at 200 trees.

The booster and ROSE settings match the retained trunk_control_archive.csv.
This entry point writes standard trial/audit rows in a new output directory;
the historical one-shot weighted baseline is not used by the current analysis.
"""
import os

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/rose200_organic")

from engine import launcher, plan, runners  # noqa: E402  (env first)

LEARNER = "xgb_rose200_organic"
BOOSTER = dict(n_estimators=200, learning_rate=.05, max_depth=6,
               subsample=1., colsample_bytree=1., tree_method="hist", n_jobs=4,
               objective="binary:logistic", base_score=.5, verbosity=0,
               eval_metric="logloss")
runners.LEARNERS[LEARNER] = runners.Learner("row", "tree", note=__doc__)
_factory = runners.make_row_learner


def make_row_learner(learner, seed):
    if learner == LEARNER:
        import xgboost as xgb
        return xgb.XGBClassifier(**BOOSTER, random_state=seed)
    return _factory(learner, seed)


runners.make_row_learner = make_row_learner
ORDERS = [launcher.Order("rose_organic_200", 1, plan.P0, plan.ORGANIC,
                        (launcher.Cell(LEARNER, "rose"),))]

if __name__ == "__main__":
    launcher.main(ORDERS)
