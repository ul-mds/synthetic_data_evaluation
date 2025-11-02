from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier 

# Map string names to callables
CLASSIFIER_CLASSES = {
    "lr": LogisticRegression,
    "mlp": MLPClassifier,
    "rfc": RandomForestClassifier,
    "xgb": XGBClassifier
}