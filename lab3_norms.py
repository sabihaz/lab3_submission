import tensorflow as tf
import numpy as np

# ============================================================
# 0. Dataset: Fashion-MNIST
# ============================================================

def load_data():
    """
    Load Fashion-MNIST, normalize to [0,1], and flatten 28x28 -> 784.
    """
    (train_x, train_y), (test_x, test_y) = tf.keras.datasets.fashion_mnist.load_data()

    # scale to [0, 1]
    train_x = train_x.astype("float32") / 255.0
    test_x = test_x.astype("float32") / 255.0

    # flatten images
    train_x = train_x.reshape(-1, 28 * 28)
    test_x = test_x.reshape(-1, 28 * 28)

    return (train_x, train_y), (test_x, test_y)


# ============================================================
# 1. Custom Normalization Functions (Basic TF ops)
# ============================================================

def my_batch_norm(inputs, gamma, beta, eps=1e-5):
    """
    Batch Normalization over batch dimension for fully-connected layer.
    inputs: [batch_size, features]
    gamma, beta: [features]
    """
    # mean and var across batch (axis=0)
    mean_batch = tf.reduce_mean(inputs, axis=0, keepdims=True)
    var_batch = tf.reduce_mean(tf.square(inputs - mean_batch), axis=0, keepdims=True)
    normalized = (inputs - mean_batch) / tf.sqrt(var_batch + eps)
    # gamma, beta are [features], broadcasting over batch dimension
    return gamma * normalized + beta


def my_layer_norm(inputs, gamma, beta, eps=1e-5):
    """
    Layer Normalization across feature dimension.
    inputs: [batch_size, features]
    gamma, beta: [features]
    """
    # mean and var across features (axis=1)
    mean_feat = tf.reduce_mean(inputs, axis=1, keepdims=True)
    var_feat = tf.reduce_mean(tf.square(inputs - mean_feat), axis=1, keepdims=True)
    normalized = (inputs - mean_feat) / tf.sqrt(var_feat + eps)
    return gamma * normalized + beta


def weight_norm_reparam(v, g, eps=1e-8):
    """
    Weight normalization: w = g * v / ||v||
    v: unconstrained weights (same shape as w)
    g: scalar or per-output vector shaped [1, units]
    """
    # normalize per column (axis=0)
    v_norm = tf.norm(v, axis=0, keepdims=True)
    w = g * v / (v_norm + eps)
    return w


# ============================================================
# 2. Custom Dense Layer With WeightNorm
# ============================================================

class DenseWN(tf.keras.layers.Layer):
    """
    Dense layer whose weights are parameterized with weight normalization.
    """

    def __init__(self, units):
        super().__init__()
        self.units = units

    def build(self, input_shape):
        inp_dim = int(input_shape[-1])

        # Unnormalized weight parameter v
        self.v = self.add_weight(
            name="v_raw",
            shape=(inp_dim, self.units),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
        )

        # Scale parameter g
        self.g = self.add_weight(
            name="g_scalar",
            shape=(1, self.units),
            initializer=tf.keras.initializers.Ones(),
            trainable=True,
        )

        # Bias term
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer=tf.keras.initializers.Zeros(),
            trainable=True,
        )

    def call(self, x):
        w = weight_norm_reparam(self.v, self.g)  # [inp_dim, units]
        return tf.matmul(x, w) + self.bias


# ============================================================
# 3. MLP Model With Optional Normalization
# ============================================================

class NormMLP(tf.keras.Model):
    """
    Simple MLP with optional normalization after first hidden layer.
    norm: 'none', 'batch', 'layer', or 'weight'
    """

    def __init__(self, hidden_units=256, num_classes=10, norm="none"):
        super().__init__()
        self.norm_type = norm
        self.hidden_units = hidden_units

        # First layer: either weight-normalized or standard dense
        if self.norm_type == "weight":
            self.layer1 = DenseWN(hidden_units)
        else:
            self.layer1 = tf.keras.layers.Dense(hidden_units)

            # Learnable scale (gamma) and shift (beta) for BN / LN
            self.gamma = self.add_weight(
                name="gamma",
                shape=(hidden_units,),
                initializer=tf.keras.initializers.Ones(),
                trainable=True,
            )
            self.beta = self.add_weight(
                name="beta",
                shape=(hidden_units,),
                initializer=tf.keras.initializers.Zeros(),
                trainable=True,
            )

        # Output layer
        self.out = tf.keras.layers.Dense(num_classes)

    def call(self, x, training=True):
        # x: [batch_size, 784]
        h = self.layer1(x)

        # Apply normalization depending on mode
        if self.norm_type == "batch":
            h = my_batch_norm(h, self.gamma, self.beta)
        elif self.norm_type == "layer":
            h = my_layer_norm(h, self.gamma, self.beta)
        # For 'weight', weight_norm is applied inside DenseWN
        # For 'none', no normalization is done

        h = tf.nn.relu(h)
        logits = self.out(h)
        return logits


# ============================================================
# 4. Training Loop (using GradientTape)
# ============================================================

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def train_epoch(model, opt, dataset):
    """
    Train model for one epoch on given dataset.
    """
    loss_avg = tf.metrics.Mean()
    acc_avg = tf.metrics.SparseCategoricalAccuracy()

    for xb, yb in dataset:
        with tf.GradientTape() as tape:
            preds = model(xb, training=True)
            loss = loss_object(yb, preds)

        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))

        loss_avg.update_state(loss)
        acc_avg.update_state(yb, preds)

    return loss_avg.result().numpy(), acc_avg.result().numpy()


def evaluate(model, dataset):
    """
    Compute loss and accuracy on a dataset without training.
    """
    loss_avg = tf.metrics.Mean()
    acc_avg = tf.metrics.SparseCategoricalAccuracy()

    for xb, yb in dataset:
        preds = model(xb, training=False)
        loss = loss_object(yb, preds)
        loss_avg.update_state(loss)
        acc_avg.update_state(yb, preds)

    return loss_avg.result().numpy(), acc_avg.result().numpy()


# ============================================================
# 5. Run Experiments: None vs BatchNorm vs LayerNorm vs WeightNorm
# ============================================================

def run_all(epochs=5, batch=128):
    """
    Train and evaluate models with different normalization options.
    """
    (train_x, train_y), (test_x, test_y) = load_data()

    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(10000).batch(batch)
    test_ds = tf.data.Dataset.from_tensor_slices((test_x, test_y)).batch(batch)

    modes = ["none", "batch", "layer", "weight"]
    summary = {}

    for mode in modes:
        print("\n--- Running Mode:", mode, "---")
        model = NormMLP(hidden_units=256, num_classes=10, norm=mode)
        opt = tf.keras.optimizers.Adam(learning_rate=1e-3)

        for ep in range(1, epochs + 1):
            train_loss, train_acc = train_epoch(model, opt, train_ds)
            test_loss, test_acc = evaluate(model, test_ds)
            print(
                f"Epoch {ep} | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
                f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
            )

        summary[mode] = (test_loss, test_acc)

    print("\nFinal Summary:")
    for k, (l, a) in summary.items():
        print(f"{k:>7} -> loss={l:.4f}, acc={a:.4f}")


# ============================================================
# 6. Compare Custom Norm vs TensorFlow Built-ins
# ============================================================

def compare_bn():
    """
    Compare custom BatchNorm with tf.keras.layers.BatchNormalization
    in terms of outputs and gradients.
    """
    tf.random.set_seed(1)
    x = tf.random.normal((16, 32))

    gamma = tf.Variable(tf.ones(32))
    beta = tf.Variable(tf.zeros(32))

    # Custom BN
    with tf.GradientTape() as t1:
        t1.watch(x)
        y_custom = my_batch_norm(x, gamma, beta)
        loss_c = tf.reduce_mean(y_custom)
    grads_c = t1.gradient(loss_c, x)

    # TensorFlow BN layer
    bn_layer = tf.keras.layers.BatchNormalization(momentum=0.0, epsilon=1e-5)
    _ = bn_layer(x, training=True)  # build variables

    with tf.GradientTape() as t2:
        t2.watch(x)
        y_tf = bn_layer(x, training=True)
        loss_tf = tf.reduce_mean(y_tf)
    grads_tf = t2.gradient(loss_tf, x)

    diff_y = tf.reduce_max(tf.abs(y_custom - y_tf))
    diff_g = tf.reduce_max(tf.abs(grads_c - grads_tf))

    print("BN output max diff:", float(diff_y.numpy()))
    print("BN grad   max diff:", float(diff_g.numpy()))


def compare_ln():
    """
    Compare custom LayerNorm with tf.keras.layers.LayerNormalization
    in terms of outputs and gradients.
    """
    tf.random.set_seed(1)
    x = tf.random.normal((16, 32))

    gamma = tf.Variable(tf.ones(32))
    beta = tf.Variable(tf.zeros(32))

    # Custom LN
    with tf.GradientTape() as t1:
        t1.watch(x)
        y_custom = my_layer_norm(x, gamma, beta)
        loss_c = tf.reduce_mean(y_custom)
    grads_c = t1.gradient(loss_c, x)

    # TensorFlow LN layer
    ln_layer = tf.keras.layers.LayerNormalization(epsilon=1e-5)
    _ = ln_layer(x)  # build

    with tf.GradientTape() as t2:
        t2.watch(x)
        y_tf = ln_layer(x)
        loss_tf = tf.reduce_mean(y_tf)
    grads_tf = t2.gradient(loss_tf, x)

    diff_y = tf.reduce_max(tf.abs(y_custom - y_tf))
    diff_g = tf.reduce_max(tf.abs(grads_c - grads_tf))

    print("LN output max diff:", float(diff_y.numpy()))
    print("LN grad   max diff:", float(diff_g.numpy()))


# ============================================================
# 7. Main
# ============================================================

if __name__ == "__main__":
    # 1) Run training experiments (none / batch / layer / weight)
    run_all(epochs=5, batch=128)

    # 2) Compare custom norms to TensorFlow implementations
    print("\n=== BatchNorm Comparison ===")
    compare_bn()

    print("\n=== LayerNorm Comparison ===")
    compare_ln()