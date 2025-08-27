
import xgboost as xgb
import numpy as np

class XGBTrainer():
    def __init__(self, params, num_boost_round, early_stopping_rounds, save_path):
        self.params = params
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.save_path = save_path
        self.model = None
        
        self.loss_obj = relative_squared_error_obj
        self.loss_eval = relative_squared_error

    def train(self, X_train, X_val, y_train, y_val, callbacks=None):
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        evals = [(dtrain, "train"), (dval, "valid")]
        
        evals_result = {}
        self.model = xgb.train(
            params = self.params,
            dtrain = dtrain,
            num_boost_round=self.num_boost_round,
            evals=evals,
            evals_result=evals_result,
            obj = self.loss_obj,
            custom_metric= self.loss_eval,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=True,
            # callbacks=[XGBoostPruningCallback(trial, "validation-logloss")]
            )

        self.model.save_model(self.save_path)

        # Callbacks (e.g. Optuna) if provided
        if callbacks:
            best_score = getattr(self.model, "best_score", None)
            for cb in callbacks:
                cb.on_epoch_end(self.model.best_iteration, best_score, None)

        return self.model

    def evaluate(self, X, y):
        dtest = xgb.DMatrix(X, label=y)
        preds = self.model.predict(dtest)
        return preds
    
    def get_loss(self, X, y):
        dtest = xgb.DMatrix(X, label=y)
        preds = self.model.predict(dtest)
        loss = self.loss_eval(preds, dtest)[1]
        return loss
    
    
# ----- Losses -----    

def relative_squared_error(preds, dmatrix):
    labels = dmatrix.get_label()
    loss = ((preds / labels) - 1) ** 2
    return 'relative_squared_error', float(np.mean(loss))



def relative_squared_error_obj(preds, dmatrix):
    labels = dmatrix.get_label()
    grad = 2 * (preds - labels) / (labels ** 2)
    hess = 2 / (labels ** 2)
    return grad, hess