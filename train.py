import os
import json
import argparse
from typing import Dict

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

def parse_args():
    p = argparse.ArgumentParser("Train pure CNN for VN banknotes")
    p.add_argument("--train_dir", type=str, default="data/train",
                   help="Thư mục train có các class con (000000..500000)")
    p.add_argument("--val_dir", type=str, default="data/val",
                   help="Thư mục val (nếu không tồn tại sẽ dùng train_dir và val_split)")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val_split", type=float, default=0.2,
                   help="Dùng khi không có val_dir")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--model_out", type=str, default="model.h5")
    p.add_argument("--labels_out", type=str, default="labels.json")
    p.add_argument("--log_csv", type=str, default="training_log.csv")
    return p.parse_args()

# -------- Dataset utils --------
def _count_images_in_dir(dirpath: str) -> Dict[str, int]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    counts = {}
    if not os.path.isdir(dirpath):
        return counts
    for cls in sorted(os.listdir(dirpath)):
        p = os.path.join(dirpath, cls)
        if not os.path.isdir(p):
            continue
        n = sum(1 for f in os.listdir(p) if os.path.splitext(f)[1].lower() in exts)
        if n > 0:
            counts[cls] = n
    return counts

def _class_weights_from_counts(class_names, counts: Dict[str, int]):
    # công thức: total / (n_classes * count_class)
    total = sum(counts.get(c, 0) for c in class_names)
    n_cls = max(1, len(class_names))
    return {i: (total / (n_cls * max(1, counts.get(c, 1)))) for i, c in enumerate(class_names)}

def make_datasets(train_dir, val_dir, img_size, batch_size, val_split, seed):
    if val_dir and os.path.isdir(val_dir):
        train_raw = tf.keras.utils.image_dataset_from_directory(
            train_dir, image_size=(img_size, img_size), batch_size=batch_size,
            shuffle=True, seed=seed, label_mode="int"
        )
        val_raw = tf.keras.utils.image_dataset_from_directory(
            val_dir, image_size=(img_size, img_size), batch_size=batch_size,
            shuffle=False, label_mode="int"
        )
    else:
        train_raw = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=val_split, subset="training", seed=seed,
            image_size=(img_size, img_size), batch_size=batch_size, label_mode="int"
        )
        val_raw = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=val_split, subset="validation", seed=seed,
            image_size=(img_size, img_size), batch_size=batch_size, label_mode="int"
        )

    # Lấy class_names TRƯỚC khi cache/prefetch
    class_names = train_raw.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_raw.cache().shuffle(8 * batch_size, seed=seed).prefetch(AUTOTUNE)
    val_ds   = val_raw.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names

# -------- Model (CNN thuần) --------
def conv_bn_relu(x, filters, k=3, s=1, l2=1e-4):
    x = layers.Conv2D(filters, k, strides=s, padding="same", use_bias=False,
                      kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def sep_block(x, filters, pool=True, l2=1e-4):
    # 2x SeparableConv + BN + ReLU
    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2),
                               pointwise_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2),
                               pointwise_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    if pool:
        x = layers.MaxPooling2D()(x)
    return x

def build_pure_cnn(num_classes, img_size):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1./255)(inputs)

    # Augmentation (on-the-fly)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.1)(x)

    # Stem
    x = conv_bn_relu(x, 32, k=3, s=1)
    x = conv_bn_relu(x, 32, k=3, s=1)
    x = layers.MaxPooling2D()(x)

    # Depthwise-separable blocks (nhẹ mà hiệu quả)
    x = sep_block(x, 64,  pool=True)
    x = sep_block(x, 128, pool=True)
    x = sep_block(x, 256, pool=True)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    args = parse_args()

    # GPU memory growth (nếu có)
    try:
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

    train_ds, val_ds, class_names = make_datasets(
        args.train_dir, args.val_dir, args.img_size, args.batch_size, args.val_split, args.seed
    )
    print(f"[i] Classes ({len(class_names)}): {class_names}")

    # Class weights để cân bằng lớp
    counts = _count_images_in_dir(args.train_dir)
    class_weights = _class_weights_from_counts(class_names, counts)
    print("[i] Class counts:", counts)
    print("[i] Class weights:", class_weights)

    # Model
    model = build_pure_cnn(num_classes=len(class_names), img_size=args.img_size)
    model.summary()

    # Callbacks
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=args.model_out, monitor="val_accuracy", mode="max",
        save_best_only=True, verbose=1
    )
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=8, restore_best_weights=True
    )
    reduce = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-5
    )
    csvlog = tf.keras.callbacks.CSVLogger(args.log_csv, append=False)

    # Train
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=[ckpt, early, reduce, csvlog],
    )

    # Lưu lần nữa (đảm bảo có file cuối cùng)
    model.save(args.model_out)
    print(f"[✓] Saved model to {args.model_out}")

    # Lưu nhãn
    class_indices = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {str(i): name for i, name in enumerate(class_names)}
    meta = {"class_indices": class_indices, "idx_to_class": idx_to_class, "image_size": args.img_size}
    with open(args.labels_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[✓] Saved labels to {args.labels_out}")
    print(f"[✓] Training log CSV: {args.log_csv}")

if __name__ == "__main__":
    main()
