# Model definitions shared by the notebooks.
import keras
from scipy.special import expit


# Weight per original class (BENIGN, DoS Hulk, FTP-Patator), so that the rare
# FTP-Patator counts as much as the other two in total.
def class_weights(labels):
    counts = labels.value_counts()
    weight = len(labels) / (len(counts) * counts)
    return labels.map(weight).to_numpy(dtype="float32")


# MLP with a linear output (a logit). The attack later needs the gradient of the
# logit, before the sigmoid, so the loss works on logits too.
def build_mlp(n_features, layers=(128, 64), dropout=0.0, learning_rate=1e-3, activation="relu"):
    model = keras.Sequential([keras.Input((n_features,))])
    for units in layers:
        model.add(keras.layers.Dense(units, activation=activation))
        if dropout:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss=keras.losses.BinaryCrossentropy(from_logits=True),
                  metrics=[keras.metrics.AUC(curve="PR", from_logits=True, name="pr_auc")])
    return model


# Train with early stopping on validation PR-AUC; returns the Keras history.
def fit_mlp(model, X_train, y_train, weights, X_val, y_val, epochs=30, batch_size=1024):
    stop = keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=3,
                                         restore_best_weights=True)
    return model.fit(X_train, y_train, sample_weight=weights, validation_data=(X_val, y_val),
                     epochs=epochs, batch_size=batch_size, callbacks=[stop], verbose=0)


# Attack score in [0, 1] from the logit.
def mlp_score(model, X):
    logits = model.predict(X, batch_size=8192, verbose=0)[:, 0]
    return expit(logits)          # sigmoid without overflow for very large logits
