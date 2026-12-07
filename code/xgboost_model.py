"""
XGBOOST: 
  1. identical feature table and identical 80 / 20 split from supervised_prep.py
  2. since xgboost only reads numbers, one hot season into four 0 / 1 flags and the label into 0 / 1 / 2 
  3. same fit / validation split as the gradient boosting tab so it's 64 / 16 / 20 for fit, validation and test
  4. first round by hand: gradients, hessians, leaf weights -G / (H + lambda) and the split gain, to be checked against xgboost
  5. tune learning rate and depth with early stopping on the validation set
  6. tune the two penalties, lambda on the leaf weights and gamma on the number of leaves
  7. refit the chosen model on the whole training set and score it once on the test set
  8. confusion matrices, feature importance and one table of every supervised model on the site
  9. explanatory diagrams for the overview
output: images/xgboost/*.png + data/clean/xgb_*.csv
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import supervised_prep as prep

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
CLEAN_DATA_FOLDER = os.path.join(THIS_FOLDER, "..", "data", "clean")
IMAGE_FOLDER = os.path.join(THIS_FOLDER, "..", "images", "xgboost")
os.makedirs(IMAGE_FOLDER, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
TEAL = "#0e7c7b"
CORAL = "#ef6f53"
NAVY = "#2b4162"
GOLD = "#e8b004"
PURPLE = "#7b5aa6"
CLASS_COLORS = {"Good": "#3bb143", "Moderate": "#efc804", "Unhealthy": "#d62728"}
TEXT_BOX = dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#ddd", alpha=0.95)
RANDOM_SEED = prep.RANDOM_SEED
CLASS_ORDER = prep.CLASS_ORDER
LABEL = prep.LABEL_COLUMN

VALIDATION_SHARE = 0.20
MAX_ROUNDS = 3000
PATIENCE = 50
LEARNING_RATES = [0.05, 0.1, 0.3]
DEPTHS = [3, 4, 5, 6, 7, 8]
LAMBDAS = [0, 1, 5, 20, 50]
GAMMAS = [0, 0.5, 1, 2, 5]

def save_figure(figure, file_name, use_tight_layout=True):
    if use_tight_layout:
        figure.tight_layout()
    figure.savefig(os.path.join(IMAGE_FOLDER, file_name), bbox_inches="tight")
    plt.close(figure)
    print("saved", file_name)

def save_table_image(table, title, file_name, note=None, number_of_rows=6, figure_width=None):
    small_table = table.head(number_of_rows).copy()
    for column_name in small_table.columns:
        if small_table[column_name].dtype == "float64":
            small_table[column_name] = small_table[column_name].round(2)
        elif str(small_table[column_name].dtype).startswith("datetime"):
            small_table[column_name] = small_table[column_name].dt.strftime("%Y-%m-%d")

    if figure_width is None:
        figure_width = min(1.75 * len(small_table.columns), 19)

    figure_height = 2.4 + 0.4 * max(0, len(small_table) - 6)
    figure, ax = plt.subplots(figsize=(figure_width, figure_height))
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=12, loc="left", pad=10)
    drawn_table = ax.table(cellText=small_table.values, colLabels=small_table.columns, cellLoc="center", loc="center")
    drawn_table.auto_set_font_size(False)
    drawn_table.set_fontsize(8)
    drawn_table.scale(1, 1.5)

    for position, cell in drawn_table.get_celld().items():
        row_number = position[0]
        if row_number == 0:
            cell.set_facecolor(TEAL)
            cell.set_text_props(color="white", fontweight="bold")
        elif row_number % 2 == 0:
            cell.set_facecolor("#e6f2f1")

    if note is not None:
        ax.annotate(note, xy=(0, -0.10), xycoords="axes fraction", fontsize=8, color="#555")

    save_figure(figure, file_name)

def draw_confusion_matrix(ax, matrix, title, colour_map):
    sns.heatmap(matrix, annot=True, fmt=",d", cmap=colour_map, cbar=False, linewidths=1.2,
                linecolor="white", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax,
                annot_kws={"fontsize": 13, "fontweight": "bold"})
    ax.set(title=title, xlabel="what the model predicted", ylabel="what the day actually was")
    ax.grid(False)

def recall_by_class(matrix):
    return np.diag(matrix) / matrix.sum(axis=1) * 100

def make_xgboost(learning_rate, depth, reg_lambda=1.0, gamma=0.0, rounds=MAX_ROUNDS, early_stopping=True):
    return XGBClassifier(n_estimators=rounds, learning_rate=learning_rate, max_depth=depth, reg_lambda=reg_lambda, gamma=gamma,
                         objective="multi:softprob", eval_metric=["merror", "mlogloss"], tree_method="hist",
                         early_stopping_rounds=PATIENCE if early_stopping else None, random_state=RANDOM_SEED, n_jobs=-1)

def fit_with_early_stopping(learning_rate, depth, reg_lambda=1.0, gamma=0.0, weights=None, validation_weights=None):
    model = make_xgboost(learning_rate, depth, reg_lambda, gamma)
    model.fit(X_fit, y_fit, sample_weight=weights, eval_set=[(X_fit, y_fit), (X_validation, y_validation)],
              sample_weight_eval_set=None if weights is None else [weights, validation_weights], verbose=False)
    history = model.evals_result()
    best = model.best_iteration
    return {
        "model": model,
        "best_round": best + 1,
        "validation_log_loss": history["validation_1"]["mlogloss"][best],
        "validation_accuracy": 1 - history["validation_1"]["merror"][best],
        "rounds_run": len(history["validation_1"]["mlogloss"]),
        "fit_curve": np.array(history["validation_0"]["mlogloss"]),
        "validation_curve": np.array(history["validation_1"]["mlogloss"]),
        "validation_error_curve": np.array(history["validation_1"]["merror"]),
        "leaves": count_leaves(model, best + 1),
    }

def count_leaves(model, rounds):
    dump = model.get_booster().get_dump(dump_format="json")[: rounds * len(CLASS_ORDER)]
    return sum(tree.count('"leaf"') for tree in dump)

# ----------------------------------------------------------------------------------
# step 1: same as the other tabs

daily_data, feature_table, train_rows, test_rows = prep.get_everything()
baseline_accuracy = prep.majority_class_accuracy(test_rows)
print("majority class baseline on the test set: {:.4f}".format(baseline_accuracy))

save_table_image(daily_data[["city", "date", "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max", "season", "us_aqi_max", "aqi_class3"]],
                 "Before: the cleaned daily table from Module 1, 28 columns wide",
                 "01_before_raw.png",
                 note="the six pollutant columns are left out on purpose since the label is calculated from them so using them would be target leakage")

# ----------------------------------------------------------------------------------
# step 2: xgboost only reads numbers. season becomes four 0 / 1 flags and the label becomes 0 / 1 / 2
# and no binning and no standardising since a tree only compares one column against one threshold

SEASON_NAMES = ["Winter", "Spring", "Summer", "Fall"]
LABEL_NUMBERS = {name: number for number, name in enumerate(CLASS_ORDER)}

def one_hot_season(rows):
    season_columns = pd.get_dummies(rows["season"]).reindex(columns=SEASON_NAMES, fill_value=0).astype(int)
    season_columns.columns = ["is_" + name for name in SEASON_NAMES]
    return season_columns.reset_index(drop=True)

def build_model_matrix(rows):
    """season turned into four 0 / 1 columns"""
    return pd.concat([rows[prep.NUMERIC_FEATURES].reset_index(drop=True), one_hot_season(rows)], axis=1)

X_train = build_model_matrix(train_rows)
X_test = build_model_matrix(test_rows)
y_train = train_rows[LABEL].map(LABEL_NUMBERS).values
y_test = test_rows[LABEL].map(LABEL_NUMBERS).values
FEATURE_NAMES = list(X_train.columns)
print("\nxgboost input: {} x {}".format(X_train.shape[0], X_train.shape[1]))
print("label numbers: " + ", ".join("{} = {}".format(name, number) for name, number in LABEL_NUMBERS.items()))

two_of_each = train_rows.groupby("season", sort=False).head(2).sort_values("season", key=lambda column: column.map({name: number for number, name in enumerate(SEASON_NAMES)}))
encoding_preview = pd.concat([two_of_each[["city", "date", "season"]].reset_index(drop=True), one_hot_season(two_of_each),
                              two_of_each[[LABEL]].reset_index(drop=True), pd.Series(two_of_each[LABEL].map(LABEL_NUMBERS).values, name="label_number")], axis=1)
save_table_image(encoding_preview,
                 "The numeric step: season becomes four 0 / 1 columns and the label becomes 0 / 1 / 2",
                 "02_numeric_step.png",
                 note="each row has exactly one 1 across the four flags. Good = 0, Moderate = 1, Unhealthy = 2 since xgboost wants the classes as whole numbers starting at 0",
                 number_of_rows=8, figure_width=15)

# ----------------------------------------------------------------------------------
# step 3: same fit / validation split as the gradient boosting tab

fit_positions, validation_positions = train_test_split(np.arange(len(y_train)), test_size=VALIDATION_SHARE,
                                                       stratify=y_train, random_state=RANDOM_SEED)
fit_positions = np.sort(fit_positions)
validation_positions = np.sort(validation_positions)
X_fit, y_fit = X_train.iloc[fit_positions], y_train[fit_positions]
X_validation, y_validation = X_train.iloc[validation_positions], y_train[validation_positions]
part = np.full(len(y_train), "fit", dtype=object)
part[validation_positions] = "validation"
print("\nfit rows: {:,}   validation rows: {:,}   test rows: {:,}".format(len(y_fit), len(y_validation), len(y_test)))
print("fit and validation overlap: {} (must be 0)".format(len(set(fit_positions) & set(validation_positions))))

# sanity check done on the same fit and validation days as gradient_boosting.py
gb_train_file = os.path.join(CLEAN_DATA_FOLDER, "gb_train.csv")
if os.path.exists(gb_train_file):
    same_split = (pd.read_csv(gb_train_file)["part"].values == part).all()
    print("same fit / validation days as the gradient boosting tab: {}".format(same_split))

readable_train = train_rows[["city", "date"]].reset_index(drop=True)
train_to_save = pd.concat([readable_train, X_train, pd.Series(y_train, name="label_number"), pd.Series(part, name="part")], axis=1)
test_to_save = pd.concat([test_rows[["city", "date"]].reset_index(drop=True), X_test, pd.Series(y_test, name="label_number")], axis=1)
train_to_save.to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_train.csv"), index=False)
test_to_save.to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_test.csv"), index=False)

save_table_image(train_to_save,
                 "The training set as xgboost receives it, ten numeric columns, the label as a number and the part",
                 "03_training_sample.png",
                 note="the same 14,640 training days as every other tab. 'part' says if a day builds the trees (fit) or judges them (validation)")
save_table_image(test_to_save,
                 "The testing set, the same format and 3,660 days kept back until the very end",
                 "04_test_sample.png",
                 note="the same test days as every other supervised tab. none of them are fit or validation days and nothing on this tab is chosen by looking at them")

figure, axes = plt.subplots(1, 2, figsize=(15, 4.9))
ax = axes[0]
part_names = ["fit (builds the trees)", "validation (early stopping and settings)", "test (scored once, at the end)"]
part_sizes = [len(y_fit), len(y_validation), len(y_test)]
part_colours = [TEAL, GOLD, CORAL]
ax.barh(part_names[::-1], part_sizes[::-1], color=part_colours[::-1], height=0.55)
for position, count in enumerate(part_sizes[::-1]):
    fits_inside = count > 0.5 * max(part_sizes)
    ax.annotate("{:,} days  ({:.0f}%)".format(count, 100 * count / len(feature_table)), (count, position), va="center",
                ha="right" if fits_inside else "left", color="white" if fits_inside else "#222", fontweight="bold",
                xytext=(-10 if fits_inside else 8, 0), textcoords="offset points")
ax.set(title="64 / 16 / 20: three parts, no day in more than one", xlabel="number of days", xlim=(0, max(part_sizes) * 1.12))
ax.annotate("exactly the same three parts as the\nGradient Boosting tab same seed", xy=(0.50, 0.28), xycoords="axes fraction", fontsize=9.5, color="#333", bbox=TEXT_BOX)

ax = axes[1]
bar_positions = np.arange(len(CLASS_ORDER))
for offset, (name, labels), colour in zip([-0.27, 0, 0.27], [("fit", y_fit), ("validation", y_validation), ("test", y_test)], part_colours):
    values = [100 * (labels == number).mean() for number in range(len(CLASS_ORDER))]
    ax.bar(bar_positions + offset, values, width=0.27, color=colour, edgecolor="white", label=name)
    for position, value in enumerate(values):
        ax.annotate("{:.1f}".format(value), (position + offset, value), ha="center", va="bottom", fontsize=8.5)
ax.set(title="stratified: the same class mix in all three", xlabel="air quality class", ylabel="percent of that part", xticks=bar_positions, xticklabels=CLASS_ORDER, ylim=(0, 72))
ax.legend(fontsize=9)
figure.suptitle("fit, validation and test sets", fontweight="bold", y=1.03)
save_figure(figure, "05_fit_validation_test.png")

# ----------------------------------------------------------------------------------
# step 4: first round by hand. 
# g = p - y and h = 2 p (1 - p) added up in each leaf
# leaf = -G / (H + lambda)
# gain = 1/2 [ GL^2/(HL+lambda) + GR^2/(HR+lambda) - (GL+GR)^2/(HL+HR+lambda) ] - gamma

HAND_LAMBDA = 1.0
first_round = XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=HAND_LAMBDA, gamma=0, min_child_weight=0,
                            objective="multi:softprob", tree_method="exact", random_state=RANDOM_SEED).fit(X_fit, y_fit)
config = json.loads(first_round.get_booster().save_config())
sklearn_style_start = np.log([(y_fit == number).mean() for number in range(len(CLASS_ORDER))])
starting_scores = sklearn_style_start - sklearn_style_start.mean()
xgboost_start = np.array(json.loads(config["learner"]["learner_model_param"]["base_score"]))
print("\nstarting scores by hand {} xgboost {}".format(np.round(starting_scores, 4), np.round(xgboost_start, 4)))

starting_probabilities = np.exp(starting_scores) / np.exp(starting_scores).sum()
first_trees = [json.loads(tree) for tree in first_round.get_booster().get_dump(dump_format="json")]
leaf_rows = []
for number, class_name in enumerate(CLASS_ORDER):
    tree = first_trees[number]
    feature = tree["split"]
    threshold = tree["split_condition"]
    p = starting_probabilities[number]
    gradient = np.full(len(y_fit), p) - (y_fit == number).astype(float)
    hessian = np.full(len(y_fit), 2 * p * (1 - p))
    goes_left = X_fit[feature].values < threshold
    G_left, H_left = gradient[goes_left].sum(), hessian[goes_left].sum()
    G_right, H_right = gradient[~goes_left].sum(), hessian[~goes_left].sum()
    gain = 0.5 * (G_left ** 2 / (H_left + HAND_LAMBDA) + G_right ** 2 / (H_right + HAND_LAMBDA) - (G_left + G_right) ** 2 / (H_left + H_right + HAND_LAMBDA))
    xgboost_leaves = {child["nodeid"]: child["leaf"] for child in tree["children"]}
    for side, G, H, node in [("yes", G_left, H_left, tree["yes"]), ("no", G_right, H_right, tree["no"])]:
        leaf_rows.append({"class_tree": class_name, "question": "{} < {:.2f}".format(feature, threshold), "side": side,
                          "days": int(goes_left.sum() if side == "yes" else (~goes_left).sum()), "G": G, "H": H,
                          "leaf_by_hand": -G / (H + HAND_LAMBDA), "xgboost_leaf": xgboost_leaves[node], "split_gain": gain})
leaf_table = pd.DataFrame(leaf_rows)

# xgboost's own trees for comparison check
print(leaf_table.round(4).to_string(index=False))
print("largest leaf difference from xgboost: {:.2e} (should be ~0, xgboost stores floats)".format(np.abs(leaf_table.leaf_by_hand - leaf_table.xgboost_leaf).max()))
leaf_table.round(5).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_first_round_by_hand.csv"), index=False)

# ----------------------------------------------------------------------------------
# step 5: learning rate and depth with early stopping on the validation set

print("\ntuning learning rate x depth with early stopping on the validation set")
depth_results = {}
depth_rows = []
for learning_rate in LEARNING_RATES:
    for depth in DEPTHS:
        result = fit_with_early_stopping(learning_rate, depth)
        depth_results[(learning_rate, depth)] = result
        depth_rows.append({"learning_rate": learning_rate, "max_depth": depth, "best_round": result["best_round"], "rounds_run": result["rounds_run"],
                           "validation_log_loss": result["validation_log_loss"], "validation_accuracy": result["validation_accuracy"], "leaves_kept": result["leaves"]})
depth_table = pd.DataFrame(depth_rows)
print(depth_table.round(4).to_string(index=False))
depth_table.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_tuning_depth_learning_rate.csv"), index=False)

best_depth_row = depth_table.loc[depth_table.validation_log_loss.idxmin()]
best_learning_rate = float(best_depth_row.learning_rate)
best_depth = int(best_depth_row.max_depth)
print("chosen: learning rate {}, depth {}, {} rounds, validation accuracy {:.4f}".format(best_learning_rate, best_depth, int(best_depth_row.best_round), best_depth_row.validation_accuracy))

# ----------------------------------------------------------------------------------
# step 6: lambda and gamma at the chosen learning rate and depth

print("\ntuning lambda x gamma at learning rate {} and depth {}".format(best_learning_rate, best_depth))
penalty_results = {}
penalty_rows = []
for reg_lambda in LAMBDAS:
    for gamma in GAMMAS:
        result = fit_with_early_stopping(best_learning_rate, best_depth, reg_lambda, gamma)
        penalty_results[(reg_lambda, gamma)] = result
        penalty_rows.append({"reg_lambda": reg_lambda, "gamma": gamma, "best_round": result["best_round"], "validation_log_loss": result["validation_log_loss"],
                             "validation_accuracy": result["validation_accuracy"], "leaves_kept": result["leaves"]})
penalty_table = pd.DataFrame(penalty_rows)
print(penalty_table.round(4).to_string(index=False))
penalty_table.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_tuning_lambda_gamma.csv"), index=False)

best_penalty_row = penalty_table.loc[penalty_table.validation_log_loss.idxmin()]
best_lambda = float(best_penalty_row.reg_lambda)
best_gamma = float(best_penalty_row.gamma)
best_rounds = int(best_penalty_row.best_round)
chosen = penalty_results[(best_lambda, best_gamma)]
print("chosen: lambda {}, gamma {}, {} rounds, validation accuracy {:.4f}, {} leaves".format(best_lambda, best_gamma, best_rounds, chosen["validation_accuracy"], chosen["leaves"]))
no_penalty = penalty_results[(0, 0)]
print("for comparison lambda 0 gamma 0: {} rounds, validation log loss {:.4f}, accuracy {:.4f}, {} leaves".format(
    no_penalty["best_round"], no_penalty["validation_log_loss"], no_penalty["validation_accuracy"], no_penalty["leaves"]))

curve_table = pd.DataFrame({"round": np.arange(1, len(chosen["validation_curve"]) + 1),
                            "fit_log_loss": chosen["fit_curve"].round(5), "validation_log_loss": chosen["validation_curve"].round(5),
                            "validation_error": chosen["validation_error_curve"].round(5)})
curve_table.to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_chosen_validation_curve.csv"), index=False)

# balanced version, early stopped on the weighted validation loss
balanced = fit_with_early_stopping(best_learning_rate, best_depth, best_lambda, best_gamma,
                                   weights=compute_sample_weight("balanced", y_fit), validation_weights=compute_sample_weight("balanced", y_validation))
print("balanced version: {} rounds".format(balanced["best_round"]))

# ----------------------------------------------------------------------------------
# step 7: refit on all 14,640 training days with the chosen round count and score once on the test set

final_model = make_xgboost(best_learning_rate, best_depth, best_lambda, best_gamma, rounds=best_rounds, early_stopping=False).fit(X_train, y_train, verbose=False)
final_predictions = final_model.predict(X_test)
final_accuracy = accuracy_score(y_test, final_predictions)
final_matrix = confusion_matrix(y_test, final_predictions, labels=range(len(CLASS_ORDER)))

balanced_model = make_xgboost(best_learning_rate, best_depth, best_lambda, best_gamma, rounds=balanced["best_round"], early_stopping=False).fit(
    X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train), verbose=False)
balanced_predictions = balanced_model.predict(X_test)
balanced_accuracy = accuracy_score(y_test, balanced_predictions)
balanced_matrix = confusion_matrix(y_test, balanced_predictions, labels=range(len(CLASS_ORDER)))

print("\non the held out test set:")
print("  always answer Moderate : {:.4f}".format(baseline_accuracy))
print("  XGBoost : {:.4f}".format(final_accuracy))
print(classification_report(y_test, final_predictions, labels=range(len(CLASS_ORDER)), target_names=CLASS_ORDER, zero_division=0))
print("  XGBoost, classes balanced : {:.4f}".format(balanced_accuracy))
print(classification_report(y_test, balanced_predictions, labels=range(len(CLASS_ORDER)), target_names=CLASS_ORDER, zero_division=0))
pd.DataFrame(final_matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_confusion_chosen.csv"))
pd.DataFrame(balanced_matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_confusion_balanced.csv"))

# ----------------------------------------------------------------------------------
# step 8: confusion matrices, feature importance and every supervised model on the same test set
# earlier models read back from their confusion matrix csv files

def read_matrix(file_name):
    path = os.path.join(CLEAN_DATA_FOLDER, file_name)
    return pd.read_csv(path, index_col=0).loc[CLASS_ORDER, CLASS_ORDER].values if os.path.exists(path) else None

gb_matrix = read_matrix("gb_confusion_chosen.csv")
panels = [(final_matrix, "XGBoost, chosen on validation\naccuracy {:.1f}%".format(final_accuracy * 100), "Blues"),
          (balanced_matrix, "XGBoost, classes balanced\naccuracy {:.1f}%".format(balanced_accuracy * 100), "Greens")]
if gb_matrix is not None:
    panels.append((gb_matrix, "Gradient boosting \naccuracy {:.1f}%".format(np.trace(gb_matrix) / gb_matrix.sum() * 100), "Oranges"))
figure, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.2))
for ax, (matrix, title, colour_map) in zip(axes, panels):
    draw_confusion_matrix(ax, matrix, title, colour_map)
    ax.title.set_fontsize(12)
figure.suptitle("Confusion matrices on the {:,} held out test days".format(len(y_test)), fontweight="bold", y=1.04)
save_figure(figure, "10_confusion_matrices.png")

# total gain and not "gain" since plain "gain" is the average per split and makes rare flags look huge
booster = final_model.get_booster()
importance = pd.DataFrame({"feature": FEATURE_NAMES})
for kind, column_name in [("total_gain", "gain"), ("weight", "weight"), ("total_cover", "cover")]:
    scores = booster.get_score(importance_type=kind)
    importance[column_name] = [scores.get(name, 0.0) for name in FEATURE_NAMES]
    importance[column_name] = importance[column_name] / importance[column_name].sum() * 100
importance = importance.sort_values("gain")
importance.round(3).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_feature_importance.csv"), index=False)
print("feature importance, percent:")
print(importance.sort_values("gain", ascending=False).round(1).to_string(index=False))

figure, axes = plt.subplots(1, 2, figsize=(16, 5.6))
ax = axes[0]
ax.barh(importance.feature, importance.gain, color=TEAL, edgecolor="white")
for position, value in enumerate(importance.gain):
    ax.annotate("{:.1f}%".format(value), (value, position), va="center", ha="left", fontsize=9, xytext=(3, 0), textcoords="offset points")
ax.set(title="total gain: how much each column improved the loss", xlabel="share of the total gain, percent", xlim=(0, importance.gain.max() * 1.18))
ax = axes[1]
bar_positions = np.arange(len(importance))
ax.barh(bar_positions + 0.2, importance.weight, height=0.4, color=CORAL, edgecolor="white", label="weight: how often it was split on")
ax.barh(bar_positions - 0.2, importance.cover, height=0.4, color=NAVY, edgecolor="white", label="total cover: how many days those splits touched")
ax.set_yticks(bar_positions)
ax.set_yticklabels(importance.feature)
ax.set(title="weight and cover, the other two ways xgboost counts", xlabel="share of the total, percent")
ax.legend(fontsize=9, loc="lower right")
figure.suptitle("Feature importance for the chosen XGBoost model", fontweight="bold", y=1.02)
save_figure(figure, "11_feature_importance.png")

MODEL_ROWS = [
    ("Always answer Moderate", "baseline", None),
    ("Multinomial NB", "Naive Bayes", "nb_confusion_multinomial.csv"),
    ("Bernoulli NB", "Naive Bayes", "nb_confusion_bernoulli.csv"),
    ("Tree 4, depth 8", "Decision Trees", "dt_confusion_tuned_gini.csv"),
    ("Tree 3, classes balanced", "Decision Trees", "dt_confusion_balanced_entropy.csv"),
    ("Single tree, depth 10 by CV", "AdaBoost", "ada_confusion_tree.csv"),
    ("Logistic regression, 3 class", "Regression", "reg_confusion_logistic_3class.csv"),
    ("AdaBoost, stumps", "AdaBoost", "ada_confusion_stumps.csv"),
    ("AdaBoost, depth 3 trees", "AdaBoost", "ada_confusion_best.csv"),
    ("Gradient boosting", "Gradient Boosting", "gb_confusion_chosen.csv"),
    ("Gradient boosting, classes balanced", "Gradient Boosting", "gb_confusion_balanced.csv"),
    ("XGBoost", "XGBoost", "this tab"),
    ("XGBoost, classes balanced", "XGBoost", "this tab balanced"),
]
baseline_matrix = np.zeros((3, 3), dtype=int)
baseline_matrix[:, 1] = np.bincount(y_test, minlength=3)

comparison_rows = []
for name, tab, source in MODEL_ROWS:
    if source is None:
        matrix = baseline_matrix
    elif source == "this tab":
        matrix = final_matrix
    elif source == "this tab balanced":
        matrix = balanced_matrix
    else:
        matrix = read_matrix(source)
    if matrix is None:
        continue
    recalls = recall_by_class(matrix)
    said_unhealthy = matrix[:, 2].sum()
    comparison_rows.append({"model": name, "tab": tab, "test_accuracy": np.trace(matrix) / matrix.sum() * 100,
                            "good_found": recalls[0], "moderate_found": recalls[1], "unhealthy_found": recalls[2],
                            "unhealthy_warnings_right": 100 * matrix[2, 2] / said_unhealthy if said_unhealthy else np.nan,
                            "correct_days": int(np.trace(matrix))})
comparison = pd.DataFrame(comparison_rows)
print("\nevery supervised model on the same 3,660 test days:")
print(comparison.round(1).to_string(index=False))
comparison.round(2).to_csv(os.path.join(CLEAN_DATA_FOLDER, "xgb_all_models_comparison.csv"), index=False)

gb_accuracy = float(comparison.loc[comparison.model == "Gradient boosting", "test_accuracy"].iloc[0]) if (comparison.model == "Gradient boosting").any() else np.nan
print("XGBoost minus gradient boosting: {:+.2f} points".format(final_accuracy * 100 - gb_accuracy))

table_for_image = comparison.copy()
table_for_image["unhealthy_warnings_right"] = table_for_image["unhealthy_warnings_right"].map(lambda value: "-" if np.isnan(value) else "{:.0f}%".format(value))
for column_name in ["test_accuracy", "good_found", "moderate_found", "unhealthy_found"]:
    table_for_image[column_name] = table_for_image[column_name].map("{:.1f}%".format)
table_for_image.columns = ["model", "tab", "test accuracy", "Good found", "Moderate found", "Unhealthy found", "Unhealthy calls right", "days right"]
save_table_image(table_for_image, "every supervised model on the site, on the same 3,660 test days", "13_all_models_table.png",
                 note="every row is read back from that tab's confusion matrix. 'Unhealthy calls right' is how many of the model's Unhealthy warnings were real",
                 number_of_rows=len(table_for_image), figure_width=17)

figure, axes = plt.subplots(1, 2, figsize=(19, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
ordered = comparison.sort_values("test_accuracy")
colours = [CORAL if tab == "XGBoost" else (TEAL if tab == "Gradient Boosting" else ("#9aa0a6" if tab == "baseline" else PURPLE)) for tab in ordered.tab]
ax.barh(ordered.model, ordered.test_accuracy, color=colours, edgecolor="white")
for position, value in enumerate(ordered.test_accuracy):
    ax.annotate("{:.1f}".format(value), (value, position), va="center", ha="left", fontsize=9, fontweight="bold", xytext=(3, 0), textcoords="offset points")
ax.axvline(baseline_accuracy * 100, color="#999", ls=":", lw=1.6)
ax.set(title="test accuracy, every supervised model on the site", xlabel="percent of the 3,660 test days right", xlim=(40, 80))
ax.tick_params(axis="y", labelsize=9)

ax = axes[1]
ax.scatter(comparison.test_accuracy, comparison.unhealthy_found, s=90, c=[CORAL if tab == "XGBoost" else (TEAL if tab == "Gradient Boosting" else ("#9aa0a6" if tab == "baseline" else PURPLE)) for tab in comparison.tab], edgecolor="black", zorder=3)
# crowded points share one label so nothing overlaps
SCATTER_LABELS = {"Tree 3, classes balanced": ("Tree 3 balanced", (6, 4)), "Gradient boosting, classes balanced": ("GB and XGBoost balanced", (-150, 8)),
                  "Gradient boosting": ("Gradient boosting", (6, 4)), "XGBoost": ("XGBoost", (6, -12)), "Single tree, depth 10 by CV": ("tree by CV", (-62, 4)),
                  "Tree 4, depth 8": ("Tree 4", (6, -10)), "Bernoulli NB": ("Bernoulli NB", (-75, 4)), "AdaBoost, depth 3 trees": ("AdaBoost depth 3", (6, 2))}
for _, row in comparison.iterrows():
    if row.model in SCATTER_LABELS:
        text, offset = SCATTER_LABELS[row.model]
        ax.annotate(text, (row.test_accuracy, row.unhealthy_found), fontsize=8, xytext=offset, textcoords="offset points")
ax.annotate("baseline, Multinomial NB, logistic\nand AdaBoost stumps all at 0", xy=(63.2, 0.5), xytext=(48, 8), textcoords="data", fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#777", lw=1))
ax.set(title="accuracy against finding the bad days", xlabel="test accuracy, percent", ylabel="percent of the 221 Unhealthy days found", xlim=(44, 78), ylim=(-5, 85))
ax.annotate("top right would be best. the models that find the\nmost bad days are the balanced ones, which give up\naccuracy for it", xy=(0.03, 0.40), xycoords="axes fraction", fontsize=9, color="#333", bbox=TEXT_BOX)

figure.suptitle("every supervised model on identicl test rows: orange is XGBoost, teal gradient boosting, purple the earlier tabs", fontweight="bold", y=1.02)
save_figure(figure, "12_all_models.png")

# ----------------------------------------------------------------------------------
# results figures for the tuning

LR_COLOURS = dict(zip(LEARNING_RATES, ["#6fb3b0", TEAL, CORAL]))
figure, axes = plt.subplots(1, 2, figsize=(16, 5.6))
for learning_rate in LEARNING_RATES:
    result = depth_results[(learning_rate, best_depth)]
    rounds_axis = np.arange(1, result["rounds_run"] + 1)
    axes[0].plot(rounds_axis, result["validation_curve"], color=LR_COLOURS[learning_rate], lw=2.3, label="learning rate {:g}, kept {} rounds".format(learning_rate, result["best_round"]))
    axes[0].scatter([result["best_round"]], [result["validation_log_loss"]], s=60, color=LR_COLOURS[learning_rate], edgecolor="black", zorder=4)
    axes[1].plot(rounds_axis, (1 - result["validation_error_curve"]) * 100, color=LR_COLOURS[learning_rate], lw=2, label="learning rate {:g}".format(learning_rate))
    axes[1].scatter([result["best_round"]], [result["validation_accuracy"] * 100], s=60, color=LR_COLOURS[learning_rate], edgecolor="black", zorder=4)
axes[0].set(title="validation log loss as rounds are added, depth {}".format(best_depth), xlabel="round", ylabel="log loss on the 2,928 validation days", ylim=(0.60, 0.80))
axes[0].legend(fontsize=9, loc="upper right")
axes[0].annotate("each curve stops {} rounds after its lowest point.\nthat is early stopping: it waited {} rounds to be\nsure and then kept the best round, the dot".format(PATIENCE, PATIENCE),
                 xy=(0.40, 0.50), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)
axes[1].axhline((y_validation == 1).mean() * 100, color="#999", ls=":", lw=1.8, label="always answer Moderate")
axes[1].set(title="validation accuracy as rounds are added, depth {}".format(best_depth), xlabel="round", ylabel="percent of validation days right", ylim=(60, 73))
axes[1].legend(fontsize=9, loc="lower right")
figure.suptitle("learning rate, number of rounds and early stopping on the validation set", fontweight="bold", y=1.02)
save_figure(figure, "06_validation_curves.png")

figure, axes = plt.subplots(1, 2, figsize=(17, 4.6))
for ax, value, title, colour_map, fmt in [(axes[0], "validation_accuracy", "validation accuracy at the kept round, percent", "YlGnBu", "{:.1f}%\n{} rounds"),
                                          (axes[1], "validation_log_loss", "validation log loss at the kept round", "YlGnBu_r", "{:.4f}\n{} rounds")]:
    heat = depth_table.pivot(index="max_depth", columns="learning_rate", values=value) * (100 if value == "validation_accuracy" else 1)
    rounds_grid = depth_table.pivot(index="max_depth", columns="learning_rate", values="best_round")
    labels = np.array([[fmt.format(heat.iloc[row, column], int(rounds_grid.iloc[row, column])) for column in range(heat.shape[1])] for row in range(heat.shape[0])])
    sns.heatmap(heat, annot=labels, fmt="", cmap=colour_map, cbar=False, linewidths=1.2, linecolor="white", ax=ax, annot_kws={"fontsize": 9.5})
    ax.set(title=title, xlabel="learning rate", ylabel="depth of each tree")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.grid(False)
figure.suptitle("Setting 1 and 2: learning rate and depth, every combinatin early stopped on the validation set", fontweight="bold", y=1.04)
save_figure(figure, "07_tuning_depth_learning_rate.png")

figure, axes = plt.subplots(1, 3, figsize=(20, 4.8))
for ax, value, title, colour_map, fmt in [(axes[0], "validation_accuracy", "validation accuracy, percent", "YlGnBu", "{:.1f}%"),
                                          (axes[1], "validation_log_loss", "validation log loss", "YlGnBu_r", "{:.4f}"),
                                          (axes[2], "leaves_kept", "leaves in the kept trees", "Purples", "{:,.0f}")]:
    heat = penalty_table.pivot(index="reg_lambda", columns="gamma", values=value) * (100 if value == "validation_accuracy" else 1)
    labels = np.array([[fmt.format(heat.iloc[row, column]) for column in range(heat.shape[1])] for row in range(heat.shape[0])])
    sns.heatmap(heat, annot=labels, fmt="", cmap=colour_map, cbar=False, linewidths=1.2, linecolor="white", ax=ax, annot_kws={"fontsize": 9.5})
    ax.set(title=title, xlabel="gamma, the price of a new leaf", ylabel="lambda, the pull on leaf weights")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.grid(False)
figure.suptitle("Setting 3 and 4: the two penalties at learning rate {:g} and depth {}".format(best_learning_rate, best_depth), fontweight="bold", y=1.04)
save_figure(figure, "08_tuning_lambda_gamma.png")

figure, ax = plt.subplots(figsize=(11, 5.4))
rounds_axis = np.arange(1, len(chosen["validation_curve"]) + 1)
ax.plot(rounds_axis, chosen["fit_curve"], color=TEAL, lw=2.2, ls="--", label="fit days (the trees were built on these)")
ax.plot(rounds_axis, chosen["validation_curve"], color=CORAL, lw=2.6, label="validation days")
ax.axvline(best_rounds, color=GOLD, ls="--", lw=2, label="best round kept: {}".format(best_rounds))
ax.axvspan(best_rounds, rounds_axis[-1], color="#f3e7c5", alpha=0.6, label="the {} rounds it waited before stopping".format(PATIENCE))
ax.set(title="early stopping on the chosen settings", xlabel="round", ylabel="log loss", ylim=(0.3, 0.85))
ax.legend(fontsize=9, loc="lower left")
save_figure(figure, "09_early_stopping_chosen.png")

# ----------------------------------------------------------------------------------
# diagrams

# diagram 1: what lambda does to a leaf, small leaves get pulled towards 0 the most
example_tree = XGBClassifier(n_estimators=1, max_depth=4, learning_rate=1.0, reg_lambda=0, gamma=0, min_child_weight=0,
                             objective="multi:softprob", tree_method="exact", random_state=RANDOM_SEED).fit(X_fit, y_fit)
unhealthy_number = LABEL_NUMBERS["Unhealthy"]
p_unhealthy = starting_probabilities[unhealthy_number]
leaf_positions = example_tree.apply(X_fit)[:, unhealthy_number]
leaf_stats = []
for leaf in np.unique(leaf_positions):
    in_leaf = leaf_positions == leaf
    G = (p_unhealthy - (y_fit[in_leaf] == unhealthy_number)).sum()
    H = in_leaf.sum() * 2 * p_unhealthy * (1 - p_unhealthy)
    leaf_stats.append({"days": int(in_leaf.sum()), "G": G, "H": H})
leaf_stats = pd.DataFrame(leaf_stats).sort_values("days").reset_index(drop=True)
picked = leaf_stats.iloc[np.unique(np.linspace(0, len(leaf_stats) - 1, 4).astype(int))]

figure, axes = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
ax.axis("off")
ax.set_title("what XGBoost adds to gradient boosting", fontweight="bold", loc="left")
lines = [
    ("objective = loss + gamma x T + 1/2 x lambda x sum of w^2", True),
    ("", False),
    ("loss - how wrong the predictions are, log loss here", False),
    ("T - the number of leaves in the tree", False),
    ("w - the value each leaf adds to the score", False),
    ("gamma - the price of every extra leaf", False),
    ("lambda - the pull of every leaf value towards 0", False),
    ("", False),
    ("best leaf value - w = - G / (H + lambda)", True),
    ("gain of a split - 1/2 [GL^2/(HL+lambda) + GR^2/(HR+lambda)", True),
    ("                    - (GL+GR)^2/(HL+HR+lambda)] - gamma", True),
    ("", False),
    ("G is the sum of the gradients p - y in the leaf, the same thing", False),
    ("gradient boosting fits. H is the sum of the second derivatives", False),
    ("2 p (1 - p), how curved the loss is there. a split is only kept", False),
    ("if its gain is above 0, so gamma prunes the tree while it grows", False),
]
for position, (line, bold) in enumerate(lines):
    ax.text(0.0, 0.96 - position * 0.058, line, fontsize=10.2, family="monospace", fontweight="bold" if bold else "normal", va="top", color=NAVY if bold else "#222")
ax.set(xlim=(0, 1), ylim=(0, 1))

ax = axes[1]
lambda_grid = np.linspace(0, 60, 300)
for (_, row), colour in zip(picked.iterrows(), [CORAL, GOLD, TEAL, NAVY]):
    unpenalised = -row.G / row.H
    ax.plot(lambda_grid, (-row.G / (row.H + lambda_grid)) / unpenalised * 100, lw=2.6, color=colour, label="leaf with {:,} days".format(int(row.days)))
ax.axhline(100, color="#999", ls=":", lw=1.4)
ax.set(title="lambda shrinks small leaves the most", xlabel="lambda", ylabel="leaf value as a percent of its value at lambda = 0", ylim=(0, 105))
ax.legend(fontsize=9.5, loc="lower left", title="real leaves, Unhealthy tree, round 1")
ax.annotate("H grows with the number of days in the leaf,\nso lambda is a big share of H + lambda only for\na small leaf. a rule built on a handful of days\ngets its say cut down the most", xy=(0.40, 0.62), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

figure.suptitle("The regularized objective: a price on leaves and a pull on leaf values", fontweight="bold", y=1.02)
save_figure(figure, "00_concept_regularized_objective.png")

# diagram 2: first round by hand and gamma pruning
figure, axes = plt.subplots(1, 2, figsize=(17, 6.0), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
ax.axis("off")
ax.set_title("round 1 by hand, depth 1, lambda = 1", fontweight="bold", loc="left")
table_rows = [["tree for", "the question", "side", "days", "G", "H", "-G / (H + 1)", "xgboost", "split gain"]]
for _, row in leaf_table.iterrows():
    table_rows.append([row.class_tree, row.question, row.side, "{:,}".format(row.days), "{:+.1f}".format(row.G), "{:.1f}".format(row.H),
                       "{:+.4f}".format(row.leaf_by_hand), "{:+.4f}".format(row.xgboost_leaf), "{:.1f}".format(row.split_gain)])
drawn = ax.table(cellText=table_rows[1:], colLabels=table_rows[0], cellLoc="center", loc="upper center", colWidths=[0.11, 0.20, 0.07, 0.09, 0.10, 0.10, 0.12, 0.10, 0.10])
drawn.auto_set_font_size(False)
drawn.set_fontsize(8.6)
drawn.scale(1, 1.6)
for position, cell in drawn.get_celld().items():
    if position[0] == 0:
        cell.set_facecolor(TEAL)
        cell.set_text_props(color="white", fontweight="bold")
    elif position[0] % 2 == 0:
        cell.set_facecolor("#e6f2f1")
ax.annotate("every day starts at the class shares, Good {:.3f}, Moderate {:.3f}, Unhealthy {:.3f}\n"
            "g = p - y and h = 2 p (1 - p) for each class, then added up on each side of the split\n"
            "the leaf values match xgboost's own trees. the split gain is what gamma has to beat".format(*starting_probabilities),
            xy=(0.0, 0.40), xycoords="axes fraction", fontsize=9.3, color="#222", bbox=TEXT_BOX, va="top")

ax = axes[1]
gamma_leaves = penalty_table[penalty_table.reg_lambda == best_lambda].sort_values("gamma")
ax.plot(gamma_leaves.gamma, gamma_leaves.leaves_kept, "o-", color=PURPLE, lw=2.5, label="leaves in the kept trees")
ax.set(title="gamma prunes: fewer leaves as the price goes up", xlabel="gamma", ylabel="leaves across all kept trees")
ax2 = ax.twinx()
ax2.plot(gamma_leaves.gamma, gamma_leaves.validation_accuracy * 100, "s--", color=CORAL, lw=2, label="validation accuracy")
ax2.set_ylabel("validation accuracy, percent", color=CORAL)
ax2.grid(False)
ax.annotate("lambda = {:g}, learning rate {:g}, depth {}".format(best_lambda, best_learning_rate, best_depth), xy=(0.30, 0.90), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)
lines_one, labels_one = ax.get_legend_handles_labels()
lines_two, labels_two = ax2.get_legend_handles_labels()
ax.legend(lines_one + lines_two, labels_one + labels_two, fontsize=9, loc="lower left")

figure.suptitle("Leaf values and split gains by hand, and gamma taking leaves away", fontweight="bold", y=1.02)
save_figure(figure, "00_concept_gain_and_gamma.png")

print("\ndone, images in images/xgboost/, tables in data/clean/xgb_*.csv")
