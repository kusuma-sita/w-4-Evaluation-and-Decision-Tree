"""Week 4 mini-lab: evaluate a shallow decision tree on the wine data.

Run:  python tree_evaluation.py
Printed output  -> outputs/results.txt
Test table      -> outputs/test_report.md
Tree text/plots -> outputs/selected_tree.txt, outputs/*.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.metrics import (confusion_matrix, classification_report, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
log = []


def say(text=""):
    print(text)
    log.append(str(text))


# ------------------------------------------------------------ data + split
wine = load_wine()
X, y = wine.data, wine.target
names = [str(c) for c in wine.target_names]
say("=== 1. Data and split ===")
say(f"load_wine: {X.shape[0]} rows, {X.shape[1]} features, classes {names}")
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y)
say(f"stratified split (75/25, seed {SEED}) -> development {len(X_dev)}, held-out test {len(X_test)}")
say(f"class counts dev {np.bincount(y_dev).tolist()}, test {np.bincount(y_test).tolist()}")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def tree(depth=None, leaf=1):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED)


def cv_scores(model):
    r = cross_validate(model, X_dev, y_dev, cv=cv, scoring="accuracy", return_train_score=True)
    return r["train_score"].mean(), r["test_score"].mean(), r["test_score"].std()


# -------------------------------------------- depth 1 / 3 / 5 / unrestricted
say("\n=== 2. Depth comparison (only depth changes; 5-fold CV on development data) ===")
say("depth        train acc   dev acc   gap (train - dev)")
depth_rows = {}
for d in [1, 3, 5, None]:
    tr, dv, sd = cv_scores(tree(d))
    depth_rows[d] = (tr, dv)
    say(f"{str(d) if d else 'unrestricted':12s} {tr:.4f}      {dv:.4f}    {tr - dv:+.4f}")

# ------------------------------------------------------------------- grid
say("\n=== 3. Grid: max_depth x min_samples_leaf (5-fold CV, development only) ===")
depths = [1, 2, 3, 4, 5, None]
leaves = [1, 3, 5, 10]
grid = {}
say("depth \\ leaf " + "".join(f"{l:>9d}" for l in leaves))
for d in depths:
    line = f"{str(d) if d else 'None':12s} "
    for l in leaves:
        _, dv, _ = cv_scores(tree(d, l))
        grid[(d, l)] = dv
        line += f"{dv:9.4f}"
    say(line)
# pick best dev accuracy; ties -> smaller depth, then larger leaf (simpler tree)
def simplicity_key(item):
    (d, l), score = item
    return (-round(score, 6), d if d is not None else 999, -l)
(best_d, best_l), best_score = sorted(grid.items(), key=simplicity_key)[0]
say(f"\nselected (best dev accuracy, ties broken toward the simpler tree): "
    f"max_depth={best_d}, min_samples_leaf={best_l}, dev CV accuracy={best_score:.4f}")

# ----------------------------------------------------- final held-out test
say("\n=== 4. Held-out test (used once, after the choice above) ===")
final = tree(best_d, best_l).fit(X_dev, y_dev)
pred = final.predict(X_test)
cm = confusion_matrix(y_test, pred)
say(f"selected tree: depth {final.get_depth()}, leaves {final.get_n_leaves()}")
say("Confusion matrix (rows = actual, columns = predicted):")
say(" " * 10 + "".join(f"{'pred_' + n[-1]:>9s}" for n in names))
for i, n in enumerate(names):
    say(f"actual_{n[-1]}  " + "".join(f"{v:9d}" for v in cm[i]))
say("\nPer-class scores:")
say(classification_report(y_test, pred, target_names=names, digits=4))
macro_f1 = f1_score(y_test, pred, average="macro")
say(f"macro F1 = {macro_f1:.4f}   accuracy = {(pred == y_test).mean():.4f}")

# one mistake in detail
wrong = np.where(pred != y_test)[0]
say("\nMistakes:")
if len(wrong) == 0:
    say("none on the held-out set")
for i in wrong:
    say(f"test row {i}: actual {names[y_test[i]]}, predicted {names[pred[i]]}")
    for f in ["flavanoids", "proline", "color_intensity", "od280/od315_of_diluted_wines"]:
        j = wine.feature_names.index(f)
        say(f"    {f} = {X_test[i, j]:.2f}   (class means: " +
            ", ".join(f"{names[c][-1]}: {X[y == c, j].mean():.2f}" for c in range(3)) + ")")

# for comparison only - NOT used to choose anything
unres = tree(None, 1).fit(X_dev, y_dev)
say(f"\nFor comparison only (not used for selection): unrestricted tree depth {unres.get_depth()}, "
    f"train acc {unres.score(X_dev, y_dev):.4f}, test acc {unres.score(X_test, y_test):.4f}")
say(f"selected tree: train acc {final.score(X_dev, y_dev):.4f}, test acc {final.score(X_test, y_test):.4f}")

with open(f"{OUT}/selected_tree.txt", "w") as f:
    f.write(export_text(final, feature_names=list(wine.feature_names)))
say("\nSelected tree rules saved to outputs/selected_tree.txt")

# ---------------------------------------------- regression metrics example
say("\n=== 5. Regression metrics on a small numeric example ===")
yt = np.array([3.0, 5.0, 2.5, 7.0])
yp = np.array([2.5, 5.0, 4.0, 8.0])
mae = mean_absolute_error(yt, yp)
mse = mean_squared_error(yt, yp)
r2 = r2_score(yt, yp)
say(f"actual = {yt.tolist()}, predicted = {yp.tolist()}")
say(f"MAE = {mae:.4f}  MSE = {mse:.4f}  RMSE = {np.sqrt(mse):.4f}  R2 = {r2:.4f}")

# ----------------------------------------------------------------- plots
plt.figure(figsize=(6, 4))
ds = [1, 3, 5, 8, 10]
trs, dvs = [], []
for d in ds:
    tr, dv, _ = cv_scores(tree(d))
    trs.append(tr); dvs.append(dv)
plt.plot(ds, trs, "o-", label="train (CV folds)")
plt.plot(ds, dvs, "s-", label="development (CV folds)")
plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.title("Tree depth vs accuracy")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(f"{OUT}/depth_vs_accuracy.png", dpi=150)
plt.close()

plt.figure(figsize=(11, 6))
plot_tree(final, feature_names=list(wine.feature_names), class_names=names, filled=True, fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUT}/selected_tree.png", dpi=150)
plt.close()

# ----------------------------------------------------------------- tests
tests = []


def add(tid, what, expected, actual, ok):
    tests.append((tid, what, expected, str(actual), bool(ok)))


add("T1", "confusion matrix total equals held-out size", f"{len(y_test)}", int(cm.sum()),
    cm.sum() == len(y_test))
# manual precision/recall for class_1 from the matrix counts
tp = cm[1, 1]; fp = cm[:, 1].sum() - tp; fn = cm[1, :].sum() - tp
man_p, man_r = tp / (tp + fp), tp / (tp + fn)
rep = classification_report(y_test, pred, output_dict=True)
add("T2", "class_1 precision/recall by hand (TP/(TP+FP), TP/(TP+FN))",
    f"P={man_p:.4f}, R={man_r:.4f} (from TP={tp}, FP={fp}, FN={fn})",
    f"sklearn P={rep['1']['precision']:.4f}, R={rep['1']['recall']:.4f}",
    np.isclose(man_p, rep["1"]["precision"]) and np.isclose(man_r, rep["1"]["recall"]))
add("T3", "MAE by hand", "(0.5+0+1.5+1)/4 = 0.75", f"{mae:.6f}", np.isclose(mae, 0.75))
add("T4", "MSE and R2 by hand", "MSE = 3.5/4 = 0.875, R2 = 1 - 3.5/12.6875 = 0.7241",
    f"MSE {mse:.4f}, R2 {r2:.4f}", np.isclose(mse, 0.875) and np.isclose(r2, 1 - 3.5 / 12.6875))
add("T5", "split sizes and stratification", "133 dev + 45 test, class proportions kept",
    f"{len(y_dev)} + {len(y_test)}, test counts {np.bincount(y_test).tolist()}",
    len(y_dev) == 133 and len(y_test) == 45 and
    np.abs(np.bincount(y_test) / 45 - np.bincount(y) / 178).max() < 0.03)
add("T6", "unrestricted tree overfits (controlled depth change)",
    "train acc ~1.0 and gap (train - dev) larger than for depth 3",
    f"gap unrestricted {depth_rows[None][0] - depth_rows[None][1]:.4f} vs depth 3 {depth_rows[3][0] - depth_rows[3][1]:.4f}",
    depth_rows[None][0] > 0.99 and
    (depth_rows[None][0] - depth_rows[None][1]) > (depth_rows[3][0] - depth_rows[3][1]))
add("T7", "depth 1 underfits", "dev accuracy of depth 1 < depth 3",
    f"{depth_rows[1][1]:.4f} vs {depth_rows[3][1]:.4f}", depth_rows[1][1] < depth_rows[3][1])
add("T8", "selected tree respects chosen depth limit",
    f"actual depth <= {best_d}", final.get_depth(), best_d is None or final.get_depth() <= best_d)
add("T9", "predictions are valid class labels, shape (45,)", "shape (45,), values in {0,1,2}",
    f"{pred.shape}, {sorted(set(pred.tolist()))}", pred.shape == (45,) and set(pred.tolist()) <= {0, 1, 2})
add("T10", "macro F1 recomputed by hand", "mean of the three per-class F1 values",
    f"{macro_f1:.4f}", np.isclose(macro_f1, np.mean([rep[str(c)]["f1-score"] for c in range(3)])))
add("T11", "boundary: single row", "shape (1,)", final.predict(X_test[:1]).shape,
    final.predict(X_test[:1]).shape == (1,))
try:
    final.predict(np.empty((0, 13)))
    emp, emp_ok = "no error", False
except ValueError:
    emp, emp_ok = "ValueError raised", True
add("T12", "boundary: empty input", "raises ValueError", emp, emp_ok)
d2 = final.predict(np.vstack([X_test[:1], X_test[:1]]))
add("T13", "boundary: duplicate rows", "same prediction twice", d2.tolist(), d2[0] == d2[1])
zero_pred = final.predict(np.zeros((1, 13)))[0]
neg_pred = final.predict(-np.ones((1, 13)))[0]
add("T14", "boundary: all-zero and all-negative rows (outside real range)",
    "still returns a valid label (tree just follows its thresholds)",
    f"zeros -> {zero_pred}, negatives -> {neg_pred}",
    zero_pred in (0, 1, 2) and neg_pred in (0, 1, 2))
again = tree(best_d, best_l).fit(X_dev, y_dev).predict(X_test)
add("T15", "re-run reproducibility", "same seed gives identical predictions",
    f"identical = {bool((again == pred).all())}", (again == pred).all())

rows = ["| ID | What is tested | Expected | Actual | Result |", "|---|---|---|---|---|"]
for t in tests:
    rows.append(f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} | {'PASS' if t[4] else 'FAIL'} |")
with open(f"{OUT}/test_report.md", "w") as f:
    f.write("# Test report (generated by tree_evaluation.py)\n\n" + "\n".join(rows) + "\n")
say("\n=== 6. Tests ===")
for t in tests:
    say(f"{t[0]}: {'PASS' if t[4] else 'FAIL'}  {t[1]} | expected: {t[2]} | actual: {t[3]}")

with open(f"{OUT}/results.txt", "w") as f:
    f.write("\n".join(log) + "\n")
