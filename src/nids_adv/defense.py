# Adversarial training of the MLP. Every batch holds the clean records plus a PGD copy
# of each attack record in it, generated on the current state of the model with the
# attacker's mask (the attacker may only increase the features he controls). Training
# stops when PR-AUC on the validation set, clean records plus PGD copies of its
# attacks, stops improving; the best weights are kept.
import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score

from .attacks import pgd
from .models import mlp_score


def _pgd_graph(model, x, low, high, steps, step_size):
    x_adv = tf.identity(x)
    for _ in range(steps):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            logit = model(x_adv, training=False)[:, 0]
        x_adv = x_adv - step_size * tf.sign(tape.gradient(logit, x_adv))
        x_adv = tf.clip_by_value(x + tf.clip_by_value(x_adv - x, low, high), 0.0, 1.0)
    return x_adv


# PR-AUC on clean records plus PGD copies of the attack records (all labelled as attacks).
def robust_pr_auc(model, X, y, eps, mask, steps):
    X_adv = pgd(model, X[y == 1], eps, mask, steps=steps)
    score = np.concatenate([mlp_score(model, X), mlp_score(model, X_adv)])
    return average_precision_score(np.concatenate([y, np.ones(len(X_adv))]), score)


def adversarial_fit(model, X_train, y_train, weights, X_val, y_val, eps, mask, steps=10, epochs=30,
                    batch_size=1024, patience=3, seed=0):
    low = tf.zeros(X_train.shape[1], tf.float32)
    high = tf.constant(eps * np.asarray(mask, "float32"))
    step_size = 2.5 * eps / steps
    loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
    optimizer = model.optimizer

    @tf.function(reduce_retracing=True)
    def train_step(x, y, w):
        is_attack = y > 0.5
        x_att, w_att = tf.boolean_mask(x, is_attack), tf.boolean_mask(w, is_attack)
        x_adv = _pgd_graph(model, x_att, low, high, steps, step_size)
        x_all = tf.concat([x, x_adv], 0)
        y_all = tf.concat([y, tf.ones_like(w_att)], 0)
        w_all = tf.concat([w, w_att], 0)
        with tf.GradientTape() as tape:
            logits = model(x_all, training=True)
            loss = loss_fn(y_all[:, None], logits, sample_weight=w_all)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    rng = np.random.default_rng(seed)
    X_train = X_train.astype("float32")
    y_train, weights = y_train.astype("float32"), weights.astype("float32")
    history = {"loss": [], "val_robust_pr_auc": []}
    best, best_weights, waited = -np.inf, None, 0
    for _ in range(epochs):
        order = rng.permutation(len(X_train))
        losses = [float(train_step(X_train[i], y_train[i], weights[i]))
                  for i in np.array_split(order, int(np.ceil(len(order) / batch_size)))]
        score = robust_pr_auc(model, X_val, y_val, eps, mask, steps)
        history["loss"].append(float(np.mean(losses)))
        history["val_robust_pr_auc"].append(score)
        if score > best:
            best, best_weights, waited = score, model.get_weights(), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.set_weights(best_weights)
    return history
