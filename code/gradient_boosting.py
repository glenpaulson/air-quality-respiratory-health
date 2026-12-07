"""
GRADIENT BOOSTING: 
  1. identical feature table and identical 80 / 20 split from supervised_prep.py
  2. one hot season into four 0 / 1 flags since sklearn's trees only read numbers
  3. validation set cut out of the training set so it's 64 / 16 / 20 for fit, validation and test
  4. residual loop by hand on Cleveland (AQI from temperature) and check against sklearn
  5. first round of the real classifier by hand: starting scores, y - p and the leaf values
  6. tune learning rate and depth on the validation set, validation loss after every tree
  7. subsampling and early stopping at the chosen settings
  8. refit the chosen model on the whole training set and score it once on the test set
  9. confusion matrices, feature importance and comparison against AdaBoost and the other tabs
  10. explanatory diagrams for the overview
output: images/gradient_boosting/*.png + data/clean/gb_*.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             classification_report, log_loss, mean_squared_error)

import supervised_prep as prep

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
CLEAN_DATA_FOLDER = os.path.join(THIS_FOLDER, "..", "data", "clean")
IMAGE_FOLDER = os.path.join(THIS_FOLDER, "..", "images", "gradient_boosting")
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
MAX_TREES = 800
LEARNING_RATES = [0.05, 0.1, 0.25, 0.5]
DEPTHS = [2, 3, 4, 5, 6, 7]
SUBSAMPLES = [1.0, 0.8, 0.5]
EXAMPLE_CITY = "Cleveland"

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

def make_boosting(learning_rate, depth, trees, subsample=1.0):
    return GradientBoostingClassifier(n_estimators=trees, learning_rate=learning_rate, max_depth=depth,
                                      subsample=subsample, random_state=RANDOM_SEED)

# ----------------------------------------------------------------------------------
# step 1: same starting point as the other supervised tabs

daily_data, feature_table, train_rows, test_rows = prep.get_everything()
baseline_accuracy = prep.majority_class_accuracy(test_rows)
print("majority class baseline on the test set: {:.4f}".format(baseline_accuracy))

# AQI number only needed for the 1-D example in step 4
train_rows["us_aqi_max"] = daily_data["us_aqi_max"].values[train_rows.row_id.values]

save_table_image(daily_data[["city", "date", "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max", "season", "us_aqi_max", "aqi_class3"]],
                 "Before: the cleaned daily table from Module 1, 28 columns wide",
                 "01_before_raw.png",
                 note="the six pollutant columns are left out on purpose since the label is calculated from them hence using them would be target leakage")

# ----------------------------------------------------------------------------------
# step 2: same ten columns as the trees and AdaBoost, since a tree only compares one column against one threshold there is no binning, no standardising 
# since the trees cannot read text season is one hot encoded into four 0 / 1 

SEASON_NAMES = ["Winter", "Spring", "Summer", "Fall"]

def build_model_matrix(rows):
    season_columns = pd.get_dummies(rows["season"]).reindex(columns=SEASON_NAMES, fill_value=0).astype(int)
    season_columns.columns = ["is_" + name for name in SEASON_NAMES]
    return pd.concat([rows[prep.NUMERIC_FEATURES].reset_index(drop=True), season_columns.reset_index(drop=True)], axis=1)

X_train = build_model_matrix(train_rows)
X_test = build_model_matrix(test_rows)
y_train = train_rows[LABEL].values
y_test = test_rows[LABEL].values
FEATURE_NAMES = list(X_train.columns)

print("\ngradient boosting input: {} x {}".format(X_train.shape[0], X_train.shape[1]))
print("features: " + ", ".join(FEATURE_NAMES))

# ----------------------------------------------------------------------------------
# step 3: validation set cut out of the training set and stratified to keep the same class proportion mix

fit_positions, validation_positions = train_test_split(np.arange(len(y_train)), test_size=VALIDATION_SHARE,
                                                       stratify=y_train, random_state=RANDOM_SEED)
fit_positions = np.sort(fit_positions)
validation_positions = np.sort(validation_positions)
X_fit, y_fit = X_train.values[fit_positions], y_train[fit_positions]
X_validation, y_validation = X_train.values[validation_positions], y_train[validation_positions]

part = np.full(len(y_train), "fit", dtype=object)
part[validation_positions] = "validation"
print("\nfit rows: {:,}   validation rows: {:,}   test rows: {:,}".format(len(y_fit), len(y_validation), len(y_test)))
print("fit and validation overlap: {} (must be 0)".format(len(set(fit_positions) & set(validation_positions))))

readable_train = train_rows[["city", "date"]].reset_index(drop=True)
train_to_save = pd.concat([readable_train, X_train, pd.Series(y_train, name=LABEL), pd.Series(part, name="part")], axis=1)
train_to_save.to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_train.csv"), index=False)
pd.concat([test_rows[["city", "date"]].reset_index(drop=True), X_test, pd.Series(y_test, name=LABEL)], axis=1).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_test.csv"), index=False)

save_table_image(train_to_save,
                 "After: the matrix gradient boosting receives, six numbers, four season flags and which part each day is in",
                 "02_after_features.png",
                 note="the same ten columns as the Decision Trees and AdaBoost tabs. 'part' will say whether a training day is used to fit the trees or to judge them")

save_table_image(pd.concat([test_rows[["city", "date"]].reset_index(drop=True), X_test, pd.Series(y_test, name=LABEL)], axis=1),
                 "The testing set: the same ten columns, 3,660 days kept back until the very end",
                 "04_test_sample.png",
                 note="the same 3,660 test days like every other supervised tab. none of them are fit or validation days and nothing on this tab is chosen by looking at them")

balance_rows = []
for name, labels in [("fit", y_fit), ("validation", y_validation), ("test", y_test)]:
    balance_rows.append({"part": name, "days": len(labels), **{class_name: round(100 * (labels == class_name).mean(), 2) for class_name in CLASS_ORDER}})
balance = pd.DataFrame(balance_rows)
print(balance.to_string(index=False))

figure, axes = plt.subplots(1, 2, figsize=(15, 4.9))
ax = axes[0]
part_names = ["fit (builds the trees)", "validation (picks the settings)", "test (scored once, at the end)"]
part_sizes = [len(y_fit), len(y_validation), len(y_test)]
part_colours = [TEAL, GOLD, CORAL]
ax.barh(part_names[::-1], part_sizes[::-1], color=part_colours[::-1], height=0.55)
for position, count in enumerate(part_sizes[::-1]):
    fits_inside = count > 0.5 * max(part_sizes)
    ax.annotate("{:,} days  ({:.0f}%)".format(count, 100 * count / len(feature_table)), (count, position), va="center",
                ha="right" if fits_inside else "left", color="white" if fits_inside else "#222", fontweight="bold",
                xytext=(-10 if fits_inside else 8, 0), textcoords="offset points")
ax.set(title="64 / 16 / 20: three parts, no day in more than one", xlabel="number of days", xlim=(0, max(part_sizes) * 1.12))
ax.annotate("fit + validation together are exactly the\n14,640 training days every other tab used", xy=(0.50, 0.28), xycoords="axes fraction", fontsize=9.5, color="#333", bbox=TEXT_BOX)

ax = axes[1]
bar_positions = np.arange(len(CLASS_ORDER))
for offset, (_, row), colour in zip([-0.27, 0, 0.27], balance.iterrows(), part_colours):
    values = [row[class_name] for class_name in CLASS_ORDER]
    ax.bar(bar_positions + offset, values, width=0.27, color=colour, edgecolor="white", label=row["part"])
    for position, value in enumerate(values):
        ax.annotate("{:.1f}".format(value), (position + offset, value), ha="center", va="bottom", fontsize=8.5)
ax.set(title="stratified: the same class mix in all three", xlabel="air quality class", ylabel="percent of that part", xticks=bar_positions, xticklabels=CLASS_ORDER, ylim=(0, 72))
ax.legend(fontsize=9)

figure.suptitle("fit, validation and test sets", fontweight="bold", y=1.03)
save_figure(figure, "03_fit_validation_test.png")

# ----------------------------------------------------------------------------------
# step 4: residual loop by hand on Cleveland since temperature and AQI move together the most there

city_rows = train_rows[(train_rows.city == EXAMPLE_CITY).values]
city_part = part[(train_rows.city == EXAMPLE_CITY).values]
x_city = city_rows[["temp_mean"]].values
y_city = city_rows["us_aqi_max"].values.astype(float)
city_order = np.argsort(x_city[:, 0])
x_city, y_city, city_part = x_city[city_order], y_city[city_order], city_part[city_order]
x_city_fit, y_city_fit = x_city[city_part == "fit"], y_city[city_part == "fit"]
x_city_validation, y_city_validation = x_city[city_part == "validation"], y_city[city_part == "validation"]
print("\n{}: {} fit days and {} validation days".format(EXAMPLE_CITY, len(y_city_fit), len(y_city_validation)))

HAND_LEARNING_RATE = 0.5
F = np.full(len(y_city_fit), y_city_fit.mean())
stages = [F.copy()]
first_residuals = y_city_fit - F
first_tree = None
hand_rows = [{"round": 0, "training_mse": mean_squared_error(y_city_fit, F)}]
for round_number in range(1, 4):
    residuals = y_city_fit - F
    tree = DecisionTreeRegressor(max_depth=2, random_state=RANDOM_SEED).fit(x_city_fit, residuals)
    if first_tree is None:
        first_tree = tree
    F = F + HAND_LEARNING_RATE * tree.predict(x_city_fit)
    stages.append(F.copy())
    hand_rows.append({"round": round_number, "training_mse": mean_squared_error(y_city_fit, F)})

# skelearn for comparison check
sklearn_regressor = GradientBoostingRegressor(n_estimators=3, learning_rate=HAND_LEARNING_RATE, max_depth=2,
                                              random_state=RANDOM_SEED).fit(x_city_fit, y_city_fit)
hand_difference = np.abs(F - sklearn_regressor.predict(x_city_fit)).max()
hand_table = pd.DataFrame(hand_rows)
print("three rounds by hand, largest difference from sklearn: {:.2e} (should be ~0)".format(hand_difference))
print(hand_table.round(2).to_string(index=False))
hand_table.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_by_hand_rounds.csv"), index=False)

# ----------------------------------------------------------------------------------
# step 5: 1st round of the real three class classifier by hand where there is one score per class so every round builds three trees, one per class, each fit to y - p
# each leaf is then swapped by sklearn for: (K - 1) / K * sum(r) / sum(p (1 - p))

first_round = GradientBoostingClassifier(n_estimators=1, learning_rate=1.0, max_depth=1, random_state=RANDOM_SEED).fit(X_fit, y_fit)
K = len(CLASS_ORDER)
starting_shares = np.array([(y_fit == class_name).mean() for class_name in CLASS_ORDER])
starting_scores = np.log(starting_shares) - np.log(starting_shares).mean()
sklearn_starting_scores = first_round._raw_predict_init(X_fit[:1]).ravel()
print("\nstarting class shares: " + ", ".join("{} {:.4f}".format(name, share) for name, share in zip(CLASS_ORDER, starting_shares)))
print("starting scores by hand {} sklearn {}".format(np.round(starting_scores, 4), np.round(sklearn_starting_scores, 4)))

leaf_rows = []
for k, class_name in enumerate(CLASS_ORDER):
    pseudo_residuals = (y_fit == class_name).astype(float) - starting_shares[k]
    stump = DecisionTreeRegressor(max_depth=1, random_state=RANDOM_SEED).fit(X_fit, pseudo_residuals)
    sklearn_stump = first_round.estimators_[0, k]
    leaves = stump.apply(X_fit)
    for leaf_number, side in zip(np.unique(leaves), ["yes", "no"]):
        in_leaf = leaves == leaf_number
        newton_value = (K - 1) / K * pseudo_residuals[in_leaf].sum() / (starting_shares[k] * (1 - starting_shares[k]) * in_leaf.sum())
        leaf_rows.append({
            "class_tree": class_name,
            "question": "{} <= {:.2f}".format(FEATURE_NAMES[stump.tree_.feature[0]], stump.tree_.threshold[0]),
            "same_split_as_sklearn": bool(stump.tree_.feature[0] == sklearn_stump.tree_.feature[0] and np.isclose(stump.tree_.threshold[0], sklearn_stump.tree_.threshold[0])),
            "side": side,
            "days": int(in_leaf.sum()),
            "mean_residual": pseudo_residuals[in_leaf].mean(),
            "newton_by_hand": newton_value,
            "sklearn_leaf_value": sklearn_stump.tree_.value[leaf_number].ravel()[0],
        })
leaf_table = pd.DataFrame(leaf_rows)
print(leaf_table.round(4).to_string(index=False))
print("largest leaf difference from sklearn: {:.2e} (should be ~0)".format(np.abs(leaf_table.newton_by_hand - leaf_table.sklearn_leaf_value).max()))
leaf_table.round(5).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_first_round_leaves.csv"), index=False)

# ----------------------------------------------------------------------------------
# step 6: tuning on the validation set, staged_predict_proba gives the validation loss after every tree

def staged_scores(learning_rate, depth, subsample=1.0):
    model = make_boosting(learning_rate, depth, MAX_TREES, subsample).fit(X_fit, y_fit)
    validation_loss, validation_error, fit_loss, fit_error = [], [], [], []
    for probabilities in model.staged_predict_proba(X_validation):
        validation_loss.append(log_loss(y_validation, probabilities, labels=CLASS_ORDER))
        validation_error.append(np.mean(np.array(CLASS_ORDER)[probabilities.argmax(axis=1)] != y_validation))
    for probabilities in model.staged_predict_proba(X_fit):
        fit_loss.append(log_loss(y_fit, probabilities, labels=CLASS_ORDER))
        fit_error.append(np.mean(np.array(CLASS_ORDER)[probabilities.argmax(axis=1)] != y_fit))
    return learning_rate, depth, subsample, np.array(validation_loss), np.array(validation_error), np.array(fit_loss), np.array(fit_error)

print("\ntuning: {} learning rates x {} depths = {} fits of {} rounds (each round is 3 trees, one per class)".format(
    len(LEARNING_RATES), len(DEPTHS), len(LEARNING_RATES) * len(DEPTHS), MAX_TREES))
tuning_results = Parallel(n_jobs=-1)(delayed(staged_scores)(learning_rate, depth) for learning_rate in LEARNING_RATES for depth in DEPTHS)
curves = {(result[0], result[1]): result for result in tuning_results}

tuning_rows = []
for (learning_rate, depth), result in curves.items():
    validation_loss, validation_error = result[3], result[4]
    best_round = int(np.argmin(validation_loss)) + 1
    tuning_rows.append({"learning_rate": learning_rate, "max_depth": depth, "best_trees": best_round,
                        "validation_log_loss": validation_loss[best_round - 1],
                        "validation_accuracy_there": 1 - validation_error[best_round - 1],
                        "best_validation_accuracy_anywhere": 1 - validation_error.min(),
                        "validation_log_loss_at_{}".format(MAX_TREES): validation_loss[-1],
                        "fit_accuracy_there": 1 - result[6][best_round - 1]})
tuning_table = pd.DataFrame(tuning_rows).sort_values(["learning_rate", "max_depth"]).reset_index(drop=True)
print(tuning_table.round(4).to_string(index=False))
tuning_table.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_tuning.csv"), index=False)

best_setting = tuning_table.loc[tuning_table.validation_log_loss.idxmin()]
best_learning_rate = float(best_setting.learning_rate)
best_depth = int(best_setting.max_depth)
best_trees = int(best_setting.best_trees)
print("chosen on validation log loss: learning rate {}, depth {}, {} trees, validation accuracy {:.4f}".format(
    best_learning_rate, best_depth, best_trees, best_setting.validation_accuracy_there))

curve_table = pd.DataFrame({"trees": np.arange(1, MAX_TREES + 1)})
for (learning_rate, depth), result in sorted(curves.items()):
    curve_table["lr{}_depth{}_val_logloss".format(learning_rate, depth)] = result[3].round(5)
    curve_table["lr{}_depth{}_val_error".format(learning_rate, depth)] = result[4].round(5)
curve_table.to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_validation_curves.csv"), index=False)

LR_COLOURS = dict(zip(LEARNING_RATES, ["#6fb3b0", TEAL, NAVY, CORAL]))
trees_axis = np.arange(1, MAX_TREES + 1)
validation_majority = (y_validation == "Moderate").mean()

figure, axes = plt.subplots(1, 2, figsize=(16, 5.6))
ax = axes[0]
for learning_rate in LEARNING_RATES:
    loss_curve = curves[(learning_rate, best_depth)][3]
    ax.plot(trees_axis, loss_curve, color=LR_COLOURS[learning_rate], lw=2.3, label="learning rate {:g}".format(learning_rate))
    low = int(np.argmin(loss_curve))
    ax.scatter([low + 1], [loss_curve[low]], s=45, color=LR_COLOURS[learning_rate], edgecolor="black", zorder=4)
ax.scatter([best_trees], [best_setting.validation_log_loss], s=150, color=GOLD, edgecolor="black", zorder=5, label="kept: {} trees at {:g}".format(best_trees, best_learning_rate))
ax.set(title="validation log loss as trees are added, depth {}".format(best_depth), xlabel="number of trees (rounds)", ylabel="log loss on the 2,928 validation days", ylim=(0.60, 0.80))
ax.legend(fontsize=9, loc="upper right")
ax.annotate("every curve falls then bottoms out and turns back up.\nthe dot on each one is its lowest point. the bigger the\nlearning rate the sooner it bottoms out and the faster\nit climbs afterwards which is basically the overfitting.", xy=(0.43, 0.50), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

ax = axes[1]
for learning_rate in LEARNING_RATES:
    ax.plot(trees_axis, curves[(learning_rate, best_depth)][4] * 100, color=LR_COLOURS[learning_rate], lw=2, label="learning rate {:g}".format(learning_rate))
ax.axhline((1 - validation_majority) * 100, color="#999", ls=":", lw=1.8, label="always answer Moderate ({:.1f}%)".format((1 - validation_majority) * 100))
ax.axvline(best_trees, color=GOLD, ls="--", lw=1.8)
ax.set(title="validation error as trees are added, depth {}".format(best_depth), xlabel="number of trees (rounds)", ylabel="percent of validation days wrong", ylim=(26, 38))
ax.legend(fontsize=9, loc="upper right")
ax.annotate("error moves in steps of one day so it is\nnoisier than the log loss but it is telling the same story", xy=(0.03, 0.04), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

figure.suptitle("Picking the learning rate and the number of trees on the validation set", fontweight="bold", y=1.02)
save_figure(figure, "05_validation_curves.png")

figure, ax = plt.subplots(figsize=(10.5, 4.8))
heat = tuning_table.pivot(index="max_depth", columns="learning_rate", values="validation_log_loss")
trees_grid = tuning_table.pivot(index="max_depth", columns="learning_rate", values="best_trees")
accuracy_grid = tuning_table.pivot(index="max_depth", columns="learning_rate", values="validation_accuracy_there") * 100
labels = np.array([["{:.4f}\n{} trees, {:.1f}%".format(heat.iloc[row, column], int(trees_grid.iloc[row, column]), accuracy_grid.iloc[row, column])
                    for column in range(heat.shape[1])] for row in range(heat.shape[0])])
sns.heatmap(heat, annot=labels, fmt="", cmap="YlGnBu_r", cbar_kws={"label": "lowest validation log loss"}, linewidths=1.2, linecolor="white", ax=ax, annot_kws={"fontsize": 9})
ax.set(title="every setting tried: lowest validation log loss, the tree count it came at and the accuracy there", xlabel="learning rate", ylabel="depth of each tree")
ax.title.set_fontsize(11.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
ax.grid(False)
save_figure(figure, "06_tuning_grid.png")

# fit rows against validation rows, chosen learning rate and the biggest one
figure, axes = plt.subplots(1, 2, figsize=(16, 5.4))
for ax, learning_rate in zip(axes, [best_learning_rate, max(LEARNING_RATES)]):
    result = curves[(learning_rate, best_depth)]
    low = int(np.argmin(result[3]))
    ax.plot(trees_axis, result[5], color=TEAL, lw=2.2, ls="--", label="fit rows (the ones the trees were built on)")
    ax.plot(trees_axis, result[3], color=CORAL, lw=2.6, label="validation rows")
    ax.axvline(low + 1, color=GOLD, ls="--", lw=1.8, label="lowest validation loss, {} trees".format(low + 1))
    ax.set(title="learning rate {:g}, depth {}".format(learning_rate, best_depth), xlabel="number of trees (rounds)", ylabel="log loss", ylim=(0, 1.0))
    ax.legend(fontsize=9, loc="lower left")
    ax.annotate("after {} trees: fit {:.3f}, validation {:.3f}".format(MAX_TREES, result[5][-1], result[3][-1]), xy=(0.50, 0.88), xycoords="axes fraction", fontsize=9.5, color="#333", bbox=TEXT_BOX)
figure.suptitle("Too many trees: the fit rows keep improving while the validation rows get worse", fontweight="bold", y=1.02)
save_figure(figure, "07_fit_against_validation.png")

# ----------------------------------------------------------------------------------
# step 7: subsampling and early stopping at the chosen learning rate and depth

subsample_results = Parallel(n_jobs=-1)(delayed(staged_scores)(best_learning_rate, best_depth, subsample) for subsample in SUBSAMPLES if subsample != 1.0)
subsample_curves = {1.0: curves[(best_learning_rate, best_depth)]}
for result in subsample_results:
    subsample_curves[result[2]] = result
subsample_rows = []
for subsample, result in subsample_curves.items():
    low = int(np.argmin(result[3]))
    subsample_rows.append({"subsample": subsample, "best_trees": low + 1, "validation_log_loss": result[3][low], "validation_accuracy_there": 1 - result[4][low]})
subsample_table = pd.DataFrame(subsample_rows).sort_values("subsample", ascending=False).reset_index(drop=True)
print("\nsubsample at learning rate {}, depth {}:".format(best_learning_rate, best_depth))
print(subsample_table.round(4).to_string(index=False))
subsample_table.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_subsample.csv"), index=False)

best_subsample_row = subsample_table.loc[subsample_table.validation_log_loss.idxmin()]
best_subsample = float(best_subsample_row.subsample)
final_trees = int(best_subsample_row.best_trees)
print("chosen subsample: {} with {} trees".format(best_subsample, final_trees))

early_stopper = GradientBoostingClassifier(n_estimators=2000, learning_rate=best_learning_rate, max_depth=best_depth, subsample=best_subsample,
                                           n_iter_no_change=20, validation_fraction=0.2, tol=1e-4, random_state=RANDOM_SEED).fit(X_train.values, y_train)
print("early stopping on its own 20% of the training rows kept {} trees (the validation curve said {})".format(early_stopper.n_estimators_, final_trees))

figure, axes = plt.subplots(1, 2, figsize=(16, 5.2))
ax = axes[0]
for subsample, colour, style in zip(SUBSAMPLES, [NAVY, TEAL, CORAL], ["-", "--", "-."]):
    result = subsample_curves[subsample]
    ax.plot(trees_axis, result[3], color=colour, lw=2.3, ls=style, label="subsample {:g}".format(subsample))
    low = int(np.argmin(result[3]))
    ax.scatter([low + 1], [result[3][low]], s=60, color=colour, edgecolor="black", zorder=4)
ax.set(title="row subsampling, learning rate {:g}, depth {}".format(best_learning_rate, best_depth), xlabel="number of trees (rounds)", ylabel="validation log loss", ylim=(0.60, 0.72))
ax.legend(fontsize=9.5, loc="upper right")

ax = axes[1]
chosen_curve = subsample_curves[best_subsample][3]
ax.plot(trees_axis, chosen_curve, color=NAVY, lw=2.5, label="validation log loss, subsample {:g}".format(best_subsample))
ax.axvline(final_trees, color=GOLD, ls="--", lw=2, label="lowest point on the validation rows: {} trees".format(final_trees))
ax.axvline(early_stopper.n_estimators_, color=CORAL, ls=":", lw=2.4, label="sklearn early stopping: {} trees".format(early_stopper.n_estimators_))
ax.set(title="two ways of picking the number of trees", xlabel="number of trees or rounds", ylabel="validation log loss", ylim=(0.60, 0.72))
ax.legend(fontsize=9, loc="upper right")
ax.annotate("early stopping held out its own 20% of the training\nrows which are not the validation rows and quit once\n20 rounds in a row had not helped", xy=(0.03, 0.04), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

figure.suptitle("Subsampling the rows for each tree and early stopping", fontweight="bold", y=1.02)
save_figure(figure, "08_subsample_and_early_stopping.png")

# ----------------------------------------------------------------------------------
# step 8: refit on all 14,640 training days and score once on the test set

final_model = make_boosting(best_learning_rate, best_depth, final_trees, best_subsample).fit(X_train.values, y_train)
final_predictions = final_model.predict(X_test.values)
final_accuracy = accuracy_score(y_test, final_predictions)
final_matrix = confusion_matrix(y_test, final_predictions, labels=CLASS_ORDER)

balanced_weights = compute_sample_weight("balanced", y_fit)
balanced_search = make_boosting(best_learning_rate, best_depth, MAX_TREES, best_subsample).fit(X_fit, y_fit, sample_weight=balanced_weights)
balanced_curve = np.array([balanced_accuracy_score(y_validation, predictions) for predictions in balanced_search.staged_predict(X_validation)])
balanced_trees = int(np.argmax(balanced_curve)) + 1
print("\nbalanced weights: best validation balanced accuracy {:.4f} at {} trees".format(balanced_curve.max(), balanced_trees))
balanced_model = make_boosting(best_learning_rate, best_depth, balanced_trees, best_subsample).fit(X_train.values, y_train, sample_weight=compute_sample_weight("balanced", y_train))
balanced_predictions = balanced_model.predict(X_test.values)
balanced_accuracy = accuracy_score(y_test, balanced_predictions)
balanced_matrix = confusion_matrix(y_test, balanced_predictions, labels=CLASS_ORDER)

final_name = "Gradient boosting (lr {:g}, depth {}, {} trees)".format(best_learning_rate, best_depth, final_trees)
balanced_name = "Gradient boosting, classes balanced ({} trees)".format(balanced_trees)
print("\non the held out test set:")
print("  always answer Moderate : {:.4f}".format(baseline_accuracy))
print("  {} : {:.4f}".format(final_name, final_accuracy))
print(classification_report(y_test, final_predictions, labels=CLASS_ORDER, zero_division=0))
print("  {} : {:.4f}".format(balanced_name, balanced_accuracy))
print(classification_report(y_test, balanced_predictions, labels=CLASS_ORDER, zero_division=0))

pd.DataFrame(final_matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_confusion_chosen.csv"))
pd.DataFrame(balanced_matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_confusion_balanced.csv"))

# ----------------------------------------------------------------------------------
# step 9: against AdaBoost and everything else earlier numbers are read back from their csv files

adaboost_file = os.path.join(CLEAN_DATA_FOLDER, "ada_confusion_best.csv")
adaboost_matrix = pd.read_csv(adaboost_file, index_col=0).loc[CLASS_ORDER, CLASS_ORDER].values if os.path.exists(adaboost_file) else None
tree_file = os.path.join(CLEAN_DATA_FOLDER, "ada_confusion_tree.csv")
tree_matrix = pd.read_csv(tree_file, index_col=0).loc[CLASS_ORDER, CLASS_ORDER].values if os.path.exists(tree_file) else None

panels = [(final_matrix, "Gradient boosting, chosen on validation\naccuracy {:.1f}%".format(final_accuracy * 100), "Blues"),
          (balanced_matrix, "Gradient boosting, classes balanced\naccuracy {:.1f}%".format(balanced_accuracy * 100), "Greens")]
if adaboost_matrix is not None:
    panels.append((adaboost_matrix, "AdaBoost, depth 3 trees (AdaBoost tab)\naccuracy {:.1f}%".format(np.trace(adaboost_matrix) / adaboost_matrix.sum() * 100), "Oranges"))
figure, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.2))
for ax, (matrix, title, colour_map) in zip(axes, panels):
    draw_confusion_matrix(ax, matrix, title, colour_map)
    ax.title.set_fontsize(12)
figure.suptitle("Confusion matrices on the {:,} held out test days".format(len(y_test)), fontweight="bold", y=1.04)
save_figure(figure, "09_confusion_matrices.png")

importances = pd.DataFrame({"feature": FEATURE_NAMES, "gradient_boosting": final_model.feature_importances_}).sort_values("gradient_boosting")
importances.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_feature_importance.csv"), index=False)
print("feature importances:")
print(importances.sort_values("gradient_boosting", ascending=False).round(4).to_string(index=False))

ada_importance_file = os.path.join(CLEAN_DATA_FOLDER, "ada_feature_importance.csv")
figure, ax = plt.subplots(figsize=(10, 5.6))
bar_positions = np.arange(len(importances))
ax.barh(bar_positions + 0.2, importances.gradient_boosting * 100, height=0.4, color=TEAL, edgecolor="white", label="gradient boosting")
if os.path.exists(ada_importance_file):
    ada_importance = pd.read_csv(ada_importance_file).set_index("feature").loc[importances.feature, "adaboost_best"]
    ax.barh(bar_positions - 0.2, ada_importance.values * 100, height=0.4, color=CORAL, edgecolor="white", label="AdaBoost, depth 3 trees")
for position, value in enumerate(importances.gradient_boosting):
    ax.annotate("{:.1f}%".format(value * 100), (value * 100, position + 0.2), va="center", ha="left", fontsize=8.5, xytext=(3, 0), textcoords="offset points")
ax.set_yticks(bar_positions)
ax.set_yticklabels(importances.feature)
ax.set(title="what gradient boosting leaned on", xlabel="share of the total drop in squared error across every tree in percente")
ax.legend(fontsize=9, loc="lower right")
save_figure(figure, "10_feature_importance.png")

comparison_rows = [{"model": "always answer Moderate", "accuracy": baseline_accuracy, "family": "baseline"}]
earlier_file = os.path.join(CLEAN_DATA_FOLDER, "ada_vs_tree_comparison.csv")
if os.path.exists(earlier_file):
    for _, row in pd.read_csv(earlier_file).iterrows():
        if row.model != "always answer Moderate":
            comparison_rows.append({"model": row.model, "accuracy": row.accuracy, "family": "earlier tabs"})
comparison_rows += [{"model": balanced_name, "accuracy": balanced_accuracy, "family": "this tab"},
                    {"model": final_name, "accuracy": final_accuracy, "family": "this tab"}]
comparison = pd.DataFrame(comparison_rows)
print("\nevery three class model on the same test set:")
print(comparison.round(4).to_string(index=False))
comparison.round(4).to_csv(os.path.join(CLEAN_DATA_FOLDER, "gb_vs_adaboost_comparison.csv"), index=False)

adaboost_best = comparison[comparison.model.str.startswith("AdaBoost, depth")]
if len(adaboost_best):
    print("gradient boosting minus the best AdaBoost: {:+.2f} points".format((final_accuracy - float(adaboost_best.accuracy.iloc[0])) * 100))

def short_name(name):
    replacements = {"always answer Moderate": "baseline", "Multinomial NB (alpha=1)": "Multinomial\nNB", "Tree 1: shallow, GINI": "Tree 1\n(Part 3)",
                    "Tree 4: tuned depth, GINI": "Tree 4\n(Part 3)", "Logistic regression, 3 class": "Logistic\nregression"}
    if name in replacements:
        return replacements[name]
    if name.startswith("Single tree"):
        return "tree\nby CV"
    if name.startswith("AdaBoost, stumps"):
        return "AdaBoost\nstumps"
    if name.startswith("AdaBoost, depth"):
        return "AdaBoost\ndepth 3"
    if "balanced" in name:
        return "GB\nbalanced"
    return "Gradient\nboosting"

figure, axes = plt.subplots(1, 2, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]
family_colours = {"baseline": "#9aa0a6", "earlier tabs": PURPLE, "this tab": TEAL}
bar_colours = [family_colours[family] for family in comparison.family]
bar_colours[-1] = CORAL
bars = ax.bar([short_name(name) for name in comparison.model], comparison.accuracy * 100, color=bar_colours, edgecolor="white", width=0.62)
for bar, value in zip(bars, comparison.accuracy):
    ax.annotate("{:.1f}".format(value * 100), (bar.get_x() + bar.get_width() / 2, value * 100), ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.axhline(baseline_accuracy * 100, color="#999", ls=":", lw=1.6)
ax.set(title="test accuracy, every three class model built so far", ylabel="percent of test days classified correctly", ylim=(0, 82))
ax.tick_params(axis="x", labelsize=8.3)

ax = axes[1]
recall_sets = [("gradient boosting", final_matrix, TEAL), ("GB balanced", balanced_matrix, "#3bb143")]
if adaboost_matrix is not None:
    recall_sets.append(("AdaBoost depth 3", adaboost_matrix, CORAL))
if tree_matrix is not None:
    recall_sets.append(("tree by CV", tree_matrix, PURPLE))
width = 0.8 / len(recall_sets)
class_positions = np.arange(len(CLASS_ORDER))
for number, (name, matrix, colour) in enumerate(recall_sets):
    offset = (number - (len(recall_sets) - 1) / 2) * width
    recalls = recall_by_class(matrix)
    ax.bar(class_positions + offset, recalls, width=width, color=colour, edgecolor="white", label=name)
    for position, value in enumerate(recalls):
        ax.annotate("{:.0f}".format(value), (position + offset, value), ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set(title="recall: how many of each class it found", xlabel="air quality class", ylabel="percent of that class found", xticks=class_positions, xticklabels=CLASS_ORDER, ylim=(0, 110))
ax.legend(fontsize=8.5, loc="upper right")

figure.suptitle("Gradient boosting against AdaBoost and everything else on identical test rows", fontweight="bold", y=1.02)
save_figure(figure, "11_model_comparison.png")

# ----------------------------------------------------------------------------------
# diagrams

# diagram 1: running sum on Cleveland
figure, axes = plt.subplots(1, 2, figsize=(16, 5.6))
ax = axes[0]
ax.vlines(x_city_fit[:, 0], stages[0], y_city_fit, color=CORAL, lw=0.8, alpha=0.7)
ax.scatter(x_city_fit[:, 0], y_city_fit, s=14, color="#333", zorder=3, label="{} training days".format(EXAMPLE_CITY))
ax.axhline(stages[0][0], color=TEAL, lw=2.5, label="F0, the average AQI = {:.1f}".format(stages[0][0]))
grid = np.linspace(x_city_fit.min(), x_city_fit.max(), 400).reshape(-1, 1)
ax.plot(grid, stages[0][0] + first_tree.predict(grid), color=NAVY, lw=2.2, ls="--", label="F0 + the first tree fit to the residuals")
ax.set(title="round 1: the residuals y - F0 are the red sticks", xlabel="mean temperature, C", ylabel="daily AQI")
ax.legend(fontsize=9, loc="upper left")
ax.annotate("the first tree never sees the AQI itself.\nit only sees the red sticks the part the\naverage got wrong and learns where they\nare mostly up and where mostly down", xy=(0.20, 0.52), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

ax = axes[1]
ax.scatter(x_city_fit[:, 0], y_city_fit, s=14, color="#999", zorder=2)
for round_number, (stage, style, colour) in enumerate(zip(stages, [":", "--", "-.", "-"], [GOLD, GOLD, GOLD, NAVY])):
    ax.plot(x_city_fit[:, 0], stage, ls=style, lw=2.4, color=colour, label="after {} trees, training MSE {:.0f}".format(round_number, hand_table.training_mse[round_number]))
ax.set(title="the running sum F = F0 + 0.5 f1 + 0.5 f2 + 0.5 f3", xlabel="mean temperature, C", ylabel="daily AQI")
ax.legend(fontsize=9, loc="upper left")
ax.annotate("done by hand in the script and checked against\nsklearn's GradientBoostingRegressor. largest\ndifference {:.0e} AQI points".format(hand_difference), xy=(0.50, 0.05), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

figure.suptitle("Gradient boosting is a running sum of small trees each one fit to the leftover error", fontweight="bold", y=1.02)
save_figure(figure, "00_concept_running_sum.png")

# diagram 2: learning rate and too many trees on Cleveland
def boost_city(learning_rate, rounds):
    model = GradientBoostingRegressor(n_estimators=rounds, learning_rate=learning_rate, max_depth=2,
                                      random_state=RANDOM_SEED).fit(x_city_fit, y_city_fit)
    fit_mse = [mean_squared_error(y_city_fit, prediction) for prediction in model.staged_predict(x_city_fit)]
    validation_mse = [mean_squared_error(y_city_validation, prediction) for prediction in model.staged_predict(x_city_validation)]
    return model, np.array(fit_mse), np.array(validation_mse)

CITY_ROUNDS = 200
figure, axes = plt.subplots(1, 3, figsize=(20, 5.4))
city_models = {}
for learning_rate, colour in [(1.0, CORAL), (0.1, TEAL)]:
    model, fit_mse, validation_mse = boost_city(learning_rate, CITY_ROUNDS)
    city_models[learning_rate] = model
    rounds = np.arange(1, CITY_ROUNDS + 1)
    axes[0].plot(rounds, fit_mse, color=colour, lw=2.4, label="learning rate {:g}".format(learning_rate))
    axes[1].plot(rounds, validation_mse, color=colour, lw=2.4, label="learning rate {:g}, lowest at {} trees".format(learning_rate, int(np.argmin(validation_mse)) + 1))
    axes[1].scatter([np.argmin(validation_mse) + 1], [validation_mse.min()], s=70, color=colour, edgecolor="black", zorder=4)
    print("{} learning rate {}: validation MSE lowest {:.1f} at {} trees, {:.1f} after {}".format(EXAMPLE_CITY, learning_rate, validation_mse.min(), int(np.argmin(validation_mse)) + 1, validation_mse[-1], CITY_ROUNDS))
axes[0].set(title="training error only ever goes down", xlabel="number of trees", ylabel="MSE on the {} fit days".format(len(y_city_fit)))
axes[0].legend(fontsize=9.5)
axes[1].set(title="error on {} days it never saw".format(len(y_city_validation)), xlabel="number of trees", ylabel="MSE on the validation days")
axes[1].legend(fontsize=9.5, loc="upper right")
axes[1].annotate("past its lowest point every extra tree is\nfitting noise in the training days so the\nerror on new days climbs back up", xy=(0.30, 0.06), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

ax = axes[2]
ax.scatter(x_city_fit[:, 0], y_city_fit, s=12, color="#999")
ax.plot(grid, city_models[1.0].predict(grid), color=CORAL, lw=1.8, label="learning rate 1 after {} trees".format(CITY_ROUNDS))
ax.plot(grid, city_models[0.1].predict(grid), color=TEAL, lw=2.6, label="learning rate 0.1 after {} trees".format(CITY_ROUNDS))
ax.set(title="what the two fits look like", xlabel="mean temperature, C", ylabel="daily AQI")
ax.legend(fontsize=9, loc="upper left")

figure.suptitle("The learning rate is how big a step each tree is allowed to take", fontweight="bold", y=1.02)
save_figure(figure, "00_concept_learning_rate.png")

# diagram 3: negative gradient for different losses and the first round of the classifier
figure, axes = plt.subplots(1, 2, figsize=(17, 6.0), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
residual_grid = np.linspace(-3, 3, 400)
ax.plot(residual_grid, residual_grid, color=NAVY, lw=2.6, label="squared error: the residual y - F itself")
ax.plot(residual_grid, np.sign(residual_grid), color=CORAL, lw=2.6, label="absolute error: only its sign, +1 or -1")
ax.plot(residual_grid, np.clip(residual_grid, -1, 1), color=TEAL, lw=2.2, ls="--", label="Huber: the residual, clipped at 1")
ax.axhline(0, color="#555", lw=0.8)
ax.set(title="what each new tree is fit to: the negative gradient", xlabel="residual, y - F", ylabel="the target the next tree is given")
ax.legend(fontsize=9, loc="upper left")
ax.annotate("for a class label with log loss it is y - p:\n1 minus the probability on the right class,\n0 minus it on the others. so a day the model\nis already sure about barely moves the next tree", xy=(0.40, 0.05), xycoords="axes fraction", fontsize=9.3, color="#333", bbox=TEXT_BOX)

ax = axes[1]
ax.axis("off")
ax.set_title("round 1 of the real classifier done by hand", fontweight="bold", loc="left")
table_rows = [["tree for", "the question", "side", "days", "mean of y - p", "leaf value by hand", "sklearn"]]
for _, row in leaf_table.iterrows():
    table_rows.append([row.class_tree, row.question, row.side, "{:,}".format(row.days), "{:+.4f}".format(row.mean_residual), "{:+.4f}".format(row.newton_by_hand), "{:+.4f}".format(row.sklearn_leaf_value)])
drawn = ax.table(cellText=table_rows[1:], colLabels=table_rows[0], cellLoc="center", loc="upper center", colWidths=[0.13, 0.24, 0.08, 0.10, 0.15, 0.17, 0.12])
drawn.auto_set_font_size(False)
drawn.set_fontsize(8.8)
drawn.scale(1, 1.6)
for position, cell in drawn.get_celld().items():
    if position[0] == 0:
        cell.set_facecolor(TEAL)
        cell.set_text_props(color="white", fontweight="bold")
    elif position[0] % 2 == 0:
        cell.set_facecolor("#e6f2f1")
ax.annotate("start: every day gets the class shares, Good {:.3f}, Moderate {:.3f}, Unhealthy {:.3f}\n"
            "each class gets its own tree fit to y - p where y is 1 for that class and 0 otherwise\n"
            "the mean of y - p is on the probabiity scale. the score F is on the log odds scale so sklearn\n"
            "swaps each leaf for a newton step:  (K - 1) / K  x  sum(y - p) / sum(p (1 - p)),  with K = 3".format(*starting_shares),
            xy=(0.0, 0.02), xycoords="axes fraction", fontsize=9.3, color="#222", bbox=TEXT_BOX, va="bottom")

figure.suptitle("The negative gradient: what each tree is actually asked to predict", fontweight="bold", y=1.0)
save_figure(figure, "00_concept_negative_gradient.png")

print("\ndone, images in images/gradient_boosting/, tables in data/clean/gb_*.csv")
