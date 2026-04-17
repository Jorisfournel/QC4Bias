"""
Quick test of TrainQC components — no GPU or real data needed.

Checks:
  1. Architecture — build, I/O shapes, compilation, variable img_size
  2. Intensity augmentation — bias field
  3. Geometric augmentation — flip, rotation, scale, crop
  4. Generator — new format (fake data)
  5. Integration — 2 training steps on random data
  6. Positional encoding — model builds and trains with pos_enc=True
  7. 3D model — build and forward pass
"""

import sys
import os
import tempfile
import numpy as np
import cv2

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add parent (TrainQC) directory to path for qc_model, qc_generator_2D etc.
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
# Add src/ for qc4bias package
sys.path.insert(0, os.path.join(_root, '..', '..', 'src'))

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"

def section(t): print(f"\n{'─'*60}\n  {t}\n{'─'*60}")
def ok(m):      print(f"  {PASS}  {m}")
def fail(m):
    print(f"  {FAIL}  {m}")
    raise AssertionError(m)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Architecture
# ─────────────────────────────────────────────────────────────────────────────

def test_model():
    section("1 · qc_model.py")
    import tensorflow as tf
    from qc_model import build_qc_model, compile_model

    for n_classes in [3, 5]:
        for img_size in [64, 128]:
            model = build_qc_model(n_classes=n_classes, k=16, img_size=img_size)
            model = compile_model(model, lr=1e-3, decay=1e-5)

            B = 2
            x = np.random.rand(B, img_size, img_size, n_classes + 1).astype(np.float32)
            y = model(x, training=False)

            expected_out = 2 * n_classes
            assert y.shape == (B, 1, 1, expected_out), \
                f"Expected shape ({B},1,1,{expected_out}), got {tuple(y.shape)}"
            assert float(y.numpy().min()) >= 0.0 and float(y.numpy().max()) <= 1.0, \
                "Outputs must be in [0,1] (sigmoid)"

            ok(f"n_classes={n_classes}, img_size={img_size} -> output {tuple(y.shape)} in [0,1]")

    # Backprop
    model = build_qc_model(n_classes=5, k=8, img_size=64)
    model = compile_model(model)
    x_t = tf.constant(np.random.rand(2, 64, 64, 6).astype(np.float32))
    y_t = tf.constant(np.random.rand(2, 1, 1, 10).astype(np.float32))
    with tf.GradientTape() as tape:
        out  = model(x_t, training=True)
        loss = tf.reduce_mean((out - y_t) ** 2)
    grads = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None for g in grads), "Some gradients are None"
    ok("Backpropagation OK")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Intensity augmentation
# ─────────────────────────────────────────────────────────────────────────────

def test_intensity_augmentation():
    section("2 · Intensity augmentation (qc_generator.py)")
    from qc_generator_2D import _bias_field, apply_intensity_augmentation

    img = np.random.rand(128, 128).astype(np.float32)

    # Bias field
    for mag in [0.1, 0.4, 1.0]:
        out = _bias_field(img, magnitude=mag)
        assert out.shape == img.shape
        assert 0.0 <= out.min() and out.max() <= 1.0, "Bias field out of [0,1]"
    ok(f"_bias_field — shape & range [0,1]")

    # Pipeline (must stay in [0,1])
    for _ in range(20):
        img_test = np.random.rand(128, 128).astype(np.float32)
        out = apply_intensity_augmentation(img_test)
        assert out.shape == img_test.shape
        assert 0.0 <= out.min() and out.max() <= 1.0, \
            f"Pipeline out of [0,1]: min={out.min():.3f}, max={out.max():.3f}"
    ok(f"apply_intensity_augmentation (x20) — always in [0,1]")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Geometric augmentation
# ─────────────────────────────────────────────────────────────────────────────

def test_geometric_augmentation():
    section("3 · Geometric augmentation")
    from qc_generator_2D import apply_geometric_augmentation

    img  = np.random.rand(128, 128).astype(np.float32)
    mask = np.random.randint(0, 5, (128, 128), dtype=np.uint8)

    # Full pipeline (x20)
    for _ in range(20):
        img_t  = np.random.rand(128, 128).astype(np.float32)
        mask_t = np.random.randint(0, 5, (128, 128), dtype=np.uint8)
        img_a, mask_a = apply_geometric_augmentation(img_t, mask_t, dc_primary=0.8)
        assert img_a.shape  == (128, 128)
        assert mask_a.shape == (128, 128)
    ok("apply_geometric_augmentation (x20) — shapes OK")

    # Augmentation inhibited if DSC too low
    for _ in range(50):
        img_a, mask_a = apply_geometric_augmentation(img, mask, dc_primary=0.0,
                                                      dsc_min_for_crop=0.3)
        # With dc_primary=0.0, should return unchanged
        assert np.array_equal(img_a, img), "Should return unchanged when DSC < threshold"
    ok("apply_geometric_augmentation — inhibited when DSC < threshold")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Generator — new format
# ─────────────────────────────────────────────────────────────────────────────

def test_generator_new_format():
    section("4 · QCGenerator — new format")
    import pandas as pd
    from qc_generator_2D import QCGenerator

    N_CLASSES = 5

    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir  = os.path.join(tmpdir, 'images')
        pred_dir = os.path.join(tmpdir, 'preds')
        os.makedirs(img_dir); os.makedirs(pred_dir)

        # Create fake PNG files
        records = []
        for i in range(12):
            fname = f'slice_{i:03d}.png'
            img   = (np.random.rand(128, 128, 3) * 255).astype(np.uint8)
            pred  = np.random.randint(0, N_CLASSES, (128, 128), dtype=np.uint8)

            cv2.imwrite(os.path.join(img_dir,  fname), img)
            cv2.imwrite(os.path.join(pred_dir, fname), pred)

            records.append({
                'image_path': os.path.join(img_dir,  fname),
                'pred_path':  os.path.join(pred_dir, fname),
                'Patient_Name': f'patient{i:03d}_ED',
                'DS_Origin':    'ACDC',
                'dc_class0': np.random.rand(), 'dc_class1': np.random.rand(),
                'dc_class2': np.random.rand(), 'dc_class3': np.random.rand(),
                'dc_class4': np.random.rand(),
                'mvsf_class0': np.random.rand(), 'mvsf_class1': np.random.rand(),
                'mvsf_class2': np.random.rand(), 'mvsf_class3': np.random.rand(),
                'mvsf_class4': np.random.rand(),
            })

        df = pd.DataFrame(records)

        # Test with default img_size=128
        gen = QCGenerator(df, n_classes=N_CLASSES, batch_size=4,
                          augment=True, p_zero_image=0.3, steps_per_epoch=5)

        assert len(gen) == 5
        ok(f"__len__ = {len(gen)} steps")

        X, Y = gen[0]
        assert X.shape == (4, 128, 128, N_CLASSES + 1), \
            f"Expected X shape (4,128,128,{N_CLASSES+1}), got {X.shape}"
        assert Y.shape == (4, 1, 1, 2 * N_CLASSES), \
            f"Expected Y shape (4,1,1,{2*N_CLASSES}), got {Y.shape}"
        assert 0.0 <= X.min() and X.max() <= 1.0, "X out of [0,1]"
        assert 0.0 <= Y.min() and Y.max() <= 1.0, "Y out of [0,1]"
        ok(f"Batch: X {X.shape}, Y {Y.shape}")

        # Test with different img_size (resize on load)
        gen_64 = QCGenerator(df, n_classes=N_CLASSES, img_size=64, batch_size=4,
                             augment=False, p_zero_image=0.0, steps_per_epoch=2)
        X64, Y64 = gen_64[0]
        assert X64.shape == (4, 64, 64, N_CLASSES + 1), \
            f"Expected X shape (4,64,64,{N_CLASSES+1}), got {X64.shape}"
        ok(f"img_size=64: X {X64.shape}")

        # Test zero-image: with p=1.0, image channel must be zero
        gen_zero = QCGenerator(df, n_classes=N_CLASSES, batch_size=4,
                               augment=False, p_zero_image=1.0, steps_per_epoch=1)
        X_z, _ = gen_zero[0]
        assert X_z[:, :, :, 0].max() == 0.0, "Image channel should be zero"
        ok("p_zero_image=1.0 -> image channel = 0")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Integration — 2 training steps
# ─────────────────────────────────────────────────────────────────────────────

def test_integration():
    section("5 · Integration — 2 training steps (CPU)")
    import tensorflow as tf
    import pandas as pd
    from qc_model import build_qc_model, compile_model
    from qc_generator_2D import QCGenerator

    N_CLASSES = 5
    IMG_SIZE = 64  # smaller for speed

    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir  = os.path.join(tmpdir, 'images')
        pred_dir = os.path.join(tmpdir, 'preds')
        os.makedirs(img_dir); os.makedirs(pred_dir)

        records = []
        for i in range(8):
            fname = f'slice_{i:03d}.png'
            img   = (np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 255).astype(np.uint8)
            pred  = np.random.randint(0, N_CLASSES, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            cv2.imwrite(os.path.join(img_dir, fname), img)
            cv2.imwrite(os.path.join(pred_dir, fname), pred)
            records.append({
                'image_path': os.path.join(img_dir, fname),
                'pred_path':  os.path.join(pred_dir, fname),
                **{f'dc_class{c}': np.random.rand() for c in range(N_CLASSES)},
                **{f'mvsf_class{c}': np.random.rand() for c in range(N_CLASSES)},
            })

        df = pd.DataFrame(records)
        gen = QCGenerator(df, n_classes=N_CLASSES, img_size=IMG_SIZE,
                          batch_size=2, augment=True, steps_per_epoch=2)

        model = build_qc_model(n_classes=N_CLASSES, k=8, img_size=IMG_SIZE)
        model = compile_model(model)

        hist = model.fit(gen, epochs=1, steps_per_epoch=2, verbose=0)
        assert 'loss' in hist.history
        assert len(hist.history['loss']) == 1
        ok(f"model.fit — 2 steps, loss={hist.history['loss'][0]:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Positional encoding
# ─────────────────────────────────────────────────────────────────────────────

def test_positional_encoding():
    section("6 · Positional encoding")
    import tensorflow as tf
    from qc_model import build_qc_model, compile_model

    model = build_qc_model(n_classes=3, k=8, img_size=64, positional_encoding=True)
    model = compile_model(model)

    B = 2
    x_img = np.random.rand(B, 64, 64, 4).astype(np.float32)
    x_pos = np.random.rand(B, 1).astype(np.float32)

    y = model([x_img, x_pos], training=False)
    assert y.shape == (B, 1, 1, 6), f"Expected (2,1,1,6), got {tuple(y.shape)}"
    ok(f"pos_enc=True: output {tuple(y.shape)}")

    # Train step
    y_t = tf.constant(np.random.rand(B, 1, 1, 6).astype(np.float32))
    with tf.GradientTape() as tape:
        out = model([x_img, x_pos], training=True)
        loss = tf.reduce_mean((out - y_t) ** 2)
    grads = tape.gradient(loss, model.trainable_variables)
    assert all(g is not None for g in grads), "Some gradients are None"
    ok("pos_enc backprop OK")


# ─────────────────────────────────────────────────────────────────────────────
# 7. 3D model
# ─────────────────────────────────────────────────────────────────────────────

def test_3d_model():
    section("7 · 3D QC model")
    import tensorflow as tf

    sys.path.insert(0, _root)
    from qc_model_3d import build_qc_model_3d

    model = build_qc_model_3d(n_classes=3, img_size=32, depth=16, k=8)

    B = 1
    x = np.random.rand(B, 16, 32, 32, 4).astype(np.float32)
    y = model(x, training=False)

    assert y.shape == (B, 1, 1, 1, 6), f"Expected (1,1,1,1,6), got {tuple(y.shape)}"
    assert float(y.numpy().min()) >= 0.0 and float(y.numpy().max()) <= 1.0
    ok(f"3D model: output {tuple(y.shape)} in [0,1]")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  QUICK TEST — TrainQC")
    print("="*60)

    tests = [
        ("qc_model.py",              test_model),
        ("Intensity augmentation",   test_intensity_augmentation),
        ("Geometric augmentation",   test_geometric_augmentation),
        ("QCGenerator (new format)", test_generator_new_format),
        ("Integration (CPU)",        test_integration),
        ("Positional encoding",      test_positional_encoding),
        ("3D model",                 test_3d_model),
    ]

    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"\n  {FAIL}  FAILED in {name}:")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Results: {passed}/{len(tests)} tests passed"
          + (f"  — {failed} FAILURE(S)" if failed else "  OK"))
    print("="*60 + "\n")

    sys.exit(0 if failed == 0 else 1)
