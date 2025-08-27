
import xgboost as xgb

class XGBTrainer():
    def __init__(self, params, num_boost_round, early_stopping_rounds, save_path):
        self.params = params
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.save_path = save_path
        self.model = None

    def train(self, X_train, y_train, X_val=None, y_val=None, callbacks=None):
        dtrain = xgb.DMatrix(X_train, label=y_train)
        evals = [(dtrain, "train")]
        if X_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            evals.append((dval, "valid"))

        self.model = xgb.train(
            params=self.params,
            dtrain=dtrain,
            num_boost_round=self.num_boost_round,
            evals=evals,
            early_stopping_rounds=self.early_stopping_rounds,
        )

        self.model.save_model(self.save_path)

        # Callbacks (e.g. Optuna) if provided
        if callbacks:
            best_score = getattr(self.model, "best_score", None)
            for cb in callbacks:
                cb.on_epoch_end(self.model.best_iteration, best_score, None)

        return self.model

    def evaluate(self, X, y=None):
        dtest = xgb.DMatrix(X, label=y)
        preds = self.model.predict(dtest)
        return preds