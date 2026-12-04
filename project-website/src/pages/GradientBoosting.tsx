import { FileCode2, Database, ExternalLink } from "lucide-react";
import Figure, { Lightbox } from "../components/Figure";
import { useLightbox } from "../lib/useLightbox";

const REPO = "https://github.com/glenpaulson/air-quality-respiratory-health/blob/main";

const FINAL_MODELS = [
  ["Gradient boosting", "5", "0.1", "138", "70.5%", "72.0%", "Chosen on the validation log loss. This tab's result."],
  ["Gradient boosting, classes balanced", "5", "0.1", "75", "-", "62.2%", "Every class given the same total weight. Finds 71% of the Unhealthy days."],
  ["AdaBoost, depth 3 trees", "3", "0.25", "470", "68.8%", "68.7%", "The best model on the AdaBoost tab."],
  ["Single tree, depth by CV", "10", "-", "1 tree", "68.0%", "68.0%", "Tuned on the AdaBoost tab's five folds."],
];

const DATA_FILES = [
  ["air_quality_health_clean.csv", "The input: the full cleaned table from Module 1", "18,300 x 28"],
  ["supervised_features.csv", "The 7 features and the label, with a column saying which half each day landed in", "18,300 x 12"],
  ["gb_train.csv", "The training set exactly as gradient boosting received it, with a part column saying fit or validation", "14,640 x 14"],
  ["gb_test.csv", "The testing set in the same format, never seen during fitting or tuning", "3,660 x 13"],
  ["gb_by_hand_rounds.csv", "Training error after each of the three rounds done by hand on Cleveland", "4 rows"],
  ["gb_first_round_leaves.csv", "The first round of the real classifier by hand, leaf by leaf, next to sklearn's values", "6 rows"],
  ["gb_tuning.csv", "Lowest validation log loss, the tree count it came at and the accuracy there, for all 24 settings", "24 rows"],
  ["gb_validation_curves.csv", "Validation log loss and error after every single tree, for all 24 settings", "800 rows"],
  ["gb_subsample.csv", "Row subsampling at the chosen learning rate and depth", "3 rows"],
  ["gb_feature_importance.csv", "How much of the total improvement each column was responsible for", "10 rows"],
  ["gb_vs_adaboost_comparison.csv", "Test accuracy of every three class model built so far", "10 rows"],
];

const CONFUSIONS: { title: string; sub: string; accent: string; rows: (string | number)[][] }[] = [
  {
    title: "Gradient boosting",
    sub: "72.0% accurate",
    accent: "text-blue-700",
    rows: [
      ["Good", 589, 540, 2],
      ["Moderate", 283, 1994, 31],
      ["Unhealthy", 3, 164, 54],
    ],
  },
  {
    title: "Gradient boosting, classes balanced",
    sub: "62.2% accurate",
    accent: "text-emerald-700",
    rows: [
      ["Good", 824, 269, 38],
      ["Moderate", 625, 1295, 388],
      ["Unhealthy", 4, 60, 157],
    ],
  },
  {
    title: "AdaBoost, depth 3 trees",
    sub: "68.7% accurate",
    accent: "text-orange-700",
    rows: [
      ["Good", 452, 679, 0],
      ["Moderate", 250, 2050, 8],
      ["Unhealthy", 0, 208, 13],
    ],
  },
];

const ConfusionTable = ({ title, sub, rows, accent }: { title: string; sub: string; rows: (string | number)[][]; accent: string }) => (
  <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-6">
    <h4 className="font-bold text-gray-900">{title}</h4>
    <p className={`text-sm font-bold mb-4 ${accent}`}>{sub}</p>
    <div className="overflow-x-auto">
      <table className="w-full text-xs text-left text-gray-600">
        <thead className="text-gray-900 uppercase bg-gray-50 border-b border-gray-200">
          <tr>
            <th className="px-2 py-2">Was</th>
            <th className="px-2 py-2">Said G</th>
            <th className="px-2 py-2">Said M</th>
            <th className="px-2 py-2">Said U</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r[0] as string} className="border-b border-gray-100 last:border-0">
              <td className="px-2 py-2 font-bold text-gray-900">{r[0]}</td>
              {r.slice(1).map((value, j) => (
                <td key={j} className={`px-2 py-2 ${i === j ? `font-bold ${accent}` : ""}`}>
                  {(value as number).toLocaleString()}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  </div>
);

const GradientBoosting = () => {
  const { active, open, close } = useLightbox();

  return (
    <div className="bg-[#EBEBEB] min-h-screen pt-32 pb-24 px-6 text-[#1a1a1a]">
      <div className="max-w-6xl mx-auto">
        {/* ---------------------------------------------------------------- header */}
        <header className="mb-10">
          <p className="text-sm font-bold uppercase tracking-widest text-gray-500 mb-3">
            Supervised Learning
          </p>
          <h1 className="text-4xl md:text-5xl font-medium tracking-tight mb-6">Gradient Boosting</h1>
          <p className="text-xl text-gray-600 leading-relaxed max-w-3xl">
            Gradient boosting keeps every day the same weight and changes what the next tree is asked to predict. Each new
            tree is fit to whatever the model so far still gets wrong. Same 14,640 training days, same
            3,660 testing days and the same question as every other tab.
          </p>
        </header>

        {/* ---------------------------------------------------------------- overview */}
        <section id="overview" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">1. Overview</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 mb-14">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <h3 className="text-xl font-bold text-gray-900">A running sum of small trees</h3>
              <p>
                Gradient boosting starts from the simplest possible guess and then corrects it one small
                step at a time. To predict the AQI of a day it would start by guessing the average for
                every day. That guess is off by some amoun on each day and that amount is the
                residual the actual value minus the guess.
              </p>
              <p>
                The first tree is then fit to the <strong>residuals</strong> and not to the AQI itself. Its
                only job is to learn where the first guess was too low and where it was too high. A
                fraction of that tree's answer gets added to the guess, the residuals are worked out
                again and the next tree is fit to what is left over. So the model is just a running sum,
                F = F0 + 0.1 f1 + 0.1 f2 + ... and every term is one small tree.
              </p>
              <p>
                <strong>Predicting</strong>{" "}with it is adding up. The day goes down every tree, each
                tree gives back a number and the starting guess plus all those numbers, each one scaled
                by the learning rate, is the prediction. No votes and no weights per tree like AdaBoost
                had.
              </p>
              <p>
                The trees are kept small on purpose usualy two to five levels deep. A single small tree
                is a pretty rough model, but it does not have to be any good on its own. It only has to
                fix a little bit of what the trees before it left behind.
              </p>
            </div>

            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <h3 className="text-xl font-bold text-gray-900">Why it is called gradient boosting</h3>
              <p>
                The residual is actually a special case of something more general. For squared error
                the loss on one day is half of (y - F) squared and its slope with respect to the
                prediction F is -(y - F). Flipping the sign gives the residual. So fitting a tree to the
                residuals is the same as taking one step of gradient descent, downhill on the loss, with a
                tree deciding how big the step is for each kind of day.
              </p>
              <p>
                That means any loss with a slope can be used. Each tree is fit to the{" "}
                <strong>negative gradient</strong>{" "}of whichever loss is being used, which gets called
                the pseudo residual. For squared error that is the ordinary residual. For absolute error it
                is only the sign, +1 or -1, so one wild day cannot pull any harder than a normal one.
              </p>
              <p>
                For a class label like Good, Moderate and Unhealthy the loss is log loss and the negative
                gradient works out to y - p, as in 1 minus the probability the model gave the right
                class, or 0 minus the probability it gave a wrong one. With three classes there is one
                score per class and every round builds three trees, one for each class, so the 138 rounds
                kept below are really 414 trees.
              </p>
              <p>
                So where AdaBoost changed the <em>weights</em>{" "}of the days, gradient boosting changes
                what the trees are fit to, the <em>target</em>.
              </p>
            </div>
          </div>

          <div className="mb-14">
            <Figure
              file="images/gradient_boosting/00_concept_running_sum.png"
              title="The running sum, by hand, on Cleveland's days"
              caption="Cleveland is the city where temperature and AQI move together the most, which makes the steps easy to see.
              Left, the starting guess F0 is the average AQI of 59.1 for every day and the red sticks are the residuals. The
              dashed line is that guess plus the first tree which was fit to the sticks and not to the AQI. Right, three rounds
              with a learning rate of 0.5. Each tree adds another step to the staircase and the training error drops from 625 to
              335, 250 and then 226. The script does the three rounds by hand and sklearn's GradientBoostingRegresor gives
              exactly the same numbers."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">The learning rate and too many trees</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 mb-14">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                The <strong>learning rate</strong>{" "}is the fraction of each tree that gets added. At 1
                the whole tree goes in and each round fixes as much as it can. At 0.1 only a tenth of it
                goes in so every tree just nudges the model a little and the noise in any one tree gets
                averaged against the trees that come after it. Small steps need a lot more trees to get
                anywhere but then they usually end up somewhere better.
              </p>
              <p>
                The big difference from a random forest is that too many trees can overfit where more trees is always safe. Every boosting round fits the training days a
                little harder, so the training error only ever goes down. Once the real pattern has been
                picked up the next trees have nothing left to learn except the noise in those particular
                days and the error on new days starts climbing back up.
              </p>
              <p>
                The figure shows both of these on Cleveland again now with 49 of its days held back. With
                a learning rate of 1 the error on the held back days is lowest after just 2 trees and then
                shoots up from 377 to 553 by 200 trees. With 0.1 it is lowest at 13 trees and creeps up
                slowly from 396 to 436. So the two settings have to be picked together. A small learning
                rate is a lot less touchy about stopping at exactly the right tree and a big one needs to
                be stopped almost immediately.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/00_concept_learning_rate.png"
              title="Training error, error on new days and the fits themselves"
              caption="Left, training error for two learning rates over 200 trees which only ever falls. Middle, the error on
              49 Cleveland days the trees never saw with each curve's lowest point marked. Right, the two fits after 200 trees.
              The learning rate 1 fit has bent itself around individual days, which is overfitting."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">The negative gradient on the real classifier</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                The first round of the actual three class model are also done by hand. Every day
                starts with the class shares as its probabilities, 30.9 percent Good, 63.1 Moderate and
                6.0 Unhealthy. Each class then gets its own tree fit to y - p. For the Unhealthy tree a
                day that really was Unhealthy has a target of 1 - 0.060 = 0.940 and every other day has 0 -
                0.060 = -0.060.
              </p>
              <p>
                All three first trees pick a real weather question. Wind at 15.95 km/h for Good which
                is the same first question the Decision Trees tab found, wind at 18.25 for Moderate and
                temperature at 24.25 C for Unhealthy.
              </p>
              <p>
                There is one catch in the leaf values. The tree picks its split from y - p, which is on
                the probability scale but the model adds its answer to a score on the log odds scale. So
                sklearn swaps each leaf's mean residual for one Newton step (K - 1) / K x the sum of the
                residuals divided by the sum of p(1 - p). That is why the hot side of the Unhealthy tree
                has a mean residual of only +0.083 but a leaf value of +0.979. The hand values match
                sklearn's on all six leaves.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/00_concept_negative_gradient.png"
              title="What each tree is asked to predict"
              caption="Left, the target the next tree is given for three different losses plotted against the residual. Squared
              error gives the residual itself, absolute error only its sign and Huber something in between. Right, the first round
              of the real classifier worked by hand: the question each class's tree asked, the mean of y - p on each side and the
              Newton leaf value next to sklearn's own."
              onZoom={open}
            />
          </div>
        </section>

        {/* ---------------------------------------------------------------- data prep */}
        <section id="data" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">2. Data Preparation</h2>
          </div>

          <p className="text-gray-700 leading-relaxed max-w-4xl mb-6 text-justify hyphens-auto">
            Using the same rows as every other supervised tab through the same{" "}
            <span className="font-mono text-xs">supervised_prep.py</span>. The label is still{" "}
            <span className="font-mono text-xs">aqi_class3</span>, Good at a daily AQI of 50 or under,
            Moderate from 51 to 100 and Unhealthy above 100. The six pollutant columns the AQI is worked out
            from are still left out to avoid target leakage so the model only gets the weather, the place
            and the season.
          </p>

          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7 mb-10">
            <h3 className="font-bold text-gray-900 mb-3">Which columns and how they were prepared</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8 text-gray-700">
              <div>
                <p className="font-bold text-gray-900 mb-2">The same ten columns as the trees</p>
                <p className="text-sm leading-relaxed">
                  temp_mean, temp_range, precip, wind, latitude and longitude as they are, plus four season
                  flags. GradientBoostingClassifier is built out of regression trees so it needs numbers
                  but nothing has to be binned or standardised since a tree only ever compares one column
                  against one threshold.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">Season, the one categorical column</p>
                <p className="text-sm leading-relaxed">
                  One hot encoded into is_Winter, is_Spring, is_Summer and is_Fall, with exactly one of
                  them set to 1 on every day. All four are kept, the same as on the AdaBoost tab, since a
                  tree has no intercept for them to copy.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">A validation set this time</p>
                <p className="text-sm leading-relaxed">
                  The 14,640 training days are split again, 80 / 20 and stratified on the label. 11,712
                  days are used to fit the trees and 2,928 are held back to judge them. Watching the
                  validation loss after every single tree is the most direct way to see where adding trees
                  stops helping, so that is what picks the settings here.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">Then a refit on all of it</p>
                <p className="text-sm leading-relaxed">
                  Once the learning rate, depth and number of trees were fixed, the model was fit one more
                  time on all 14,640 training days with those settings in the same way AdaBoost was. Only then
                  did it see the test set.
                </p>
              </div>
            </div>
          </div>

          <div className="space-y-8 mb-12">
            <Figure
              file="images/gradient_boosting/01_before_raw.png"
              title="Before, the cleaned daily table from Module 1"
              caption="The same starting point as every other tab. The season column is text, which is the one thing the trees
              cannot read as it is and us_aqi_max is only shown so the label next to it is readable."
              onZoom={open}
            />
            <Figure
              file="images/gradient_boosting/02_after_features.png"
              title="After, the matrix gradient boosting receives"
              caption="Six numeric columns in their own units, four season flags, the label and a part column saying whether the
              day is used to fit the trees or to validate them. city and date are only kept for reading and are dropped before
              fitting."
              onZoom={open}
            />
            <Figure
              file="images/gradient_boosting/04_test_sample.png"
              title="The testing set, a sample of it"
              caption="The first six of the 3,660 test days, in exactly the same ten column format the model was trained on.
              These are the same test days as every other supervised tab, none of them are in the fit or validation parts and
              they were only used once, to score the final models."
              onZoom={open}
            />
            <Figure
              file="images/gradient_boosting/03_fit_validation_test.png"
              title="Fit, validation and test, three parts with no day in more than one"
              caption="Left, 11,712 fit days, 2,928 validation days and the same 3,660 test days as every other tab, split with
              the shared seed of 71. Right, stratifying keeps 30.9 / 63.1 / 6.0 percent of Good, Moderate and Unhealthy in all
              three parts, so the 221 rare Unhealthy test days are not under or over represented anywhere."
              onZoom={open}
            />
          </div>

          <div className="bg-amber-50 border border-amber-200 rounded-2xl p-7 mb-10">
            <h3 className="font-bold text-gray-900 mb-3">Why the parts have to be disjoint</h3>
            <p className="text-gray-800 leading-relaxed mb-4 text-justify hyphens-auto">
              Gradient boosting is the model on this site that can memorise the fastest. At a learning rate
              of 0.5 its log loss on the fit days dropped to 0.003 after 800 rounds, which is close to
              perfect, while on the validation days it got worse and worse, up to 1.42. If any of the
              validation or test days had also been fit days, that memorising would show up as a score that
              looks great and means nothing. The check in the script confirms 0 days are shared between fit
              and validation and the shared split already confirms 0 between training and test.
            </p>
            <p className="text-gray-800 leading-relaxed text-justify hyphens-auto">
              There is a second reason for the validation part. Picking the number of trees means looking at
              a curve and stopping where it bottoms out. If that curve came from the test set, the test set
              would be the thing choosing the model and the final score would be flattering. So every choice
              on this tab is made on the 2,928 validation days and the test set gets used once at the end.
            </p>
          </div>

          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-8">
            <div className="flex items-center gap-2 mb-5">
              <Database className="text-gray-400" size={22} />
              <h3 className="text-sm font-bold uppercase tracking-widest text-gray-500">
                The data, available to download
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left text-gray-600">
                <thead className="text-xs text-gray-900 uppercase bg-gray-50 border-b border-gray-200">
                  <tr>
                    <th className="px-4 py-3">File</th>
                    <th className="px-4 py-3">What it holds</th>
                    <th className="px-4 py-3">Size</th>
                  </tr>
                </thead>
                <tbody>
                  {DATA_FILES.map((r) => (
                    <tr key={r[0]} className="border-b border-gray-100 last:border-0">
                      <td className="px-4 py-3 font-mono text-xs">
                        <a
                          href={`${REPO}/data/clean/${r[0]}`}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-blue-600 hover:underline"
                        >
                          {r[0]}
                        </a>
                      </td>
                      <td className="px-4 py-3">{r[1]}</td>
                      <td className="px-4 py-3 whitespace-nowrap">{r[2]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-sm text-gray-500 mt-5">
              <span className="font-mono text-xs">gb_train.csv</span> holds the same days as{" "}
              <span className="font-mono text-xs">ada_train.csv</span> and{" "}
              <span className="font-mono text-xs">dt_train.csv</span>, with one extra column for the fit /
              validation part. <span className="font-mono text-xs">gb_test.csv</span> is the same test set as
              every other tab.
            </p>
          </div>
        </section>

        {/* ---------------------------------------------------------------- code */}
        <section id="code" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">3. Code</h2>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <div className="flex flex-col gap-6">
              <a
                href={`${REPO}/code/gradient_boosting.py`}
                target="_blank"
                rel="noopener noreferrer"
                className="bg-[#111111] text-white rounded-2xl p-8 hover:bg-[#1f1f1f] transition-colors flex flex-col justify-between flex-1"
              >
                <div>
                  <FileCode2 size={30} className="text-gray-500 mb-4" />
                  <h3 className="text-xl font-bold mb-2 font-mono">gradient_boosting.py</h3>
                  <p className="text-gray-400 text-sm leading-relaxed">
                    The residual loop and the first classifier round by hand, the validation curves for all
                    24 settings, subsampling, early stopping, the final fit and every figure on this page.
                  </p>
                </div>
                <span className="inline-flex items-center gap-2 text-sm font-medium mt-6 text-blue-400">
                  View on GitHub <ExternalLink size={15} />
                </span>
              </a>
              <a
                href={`${REPO}/code/supervised_prep.py`}
                target="_blank"
                rel="noopener noreferrer"
                className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7 hover:shadow-md transition-shadow"
              >
                <FileCode2 size={26} className="text-gray-400 mb-3" />
                <h3 className="text-lg font-bold mb-2 font-mono text-gray-900">supervised_prep.py</h3>
                <p className="text-gray-600 text-sm leading-relaxed">
                  The shared feature list, label and 80 / 20 split, imported by this script and by every
                  other supervised script so they all see the same rows.
                </p>
                <span className="inline-flex items-center gap-2 text-sm font-medium mt-4 text-blue-600">
                  View on GitHub <ExternalLink size={15} />
                </span>
              </a>
            </div>
            <div className="lg:col-span-2 bg-white rounded-2xl border border-gray-200 shadow-sm p-8">
              <h3 className="text-xl font-bold text-gray-900 mb-4">Language and packages</h3>
              <p className="text-gray-700 leading-relaxed mb-6">
                Python 3.13, run from the same cleaned CSV as every other tab. The three regression rounds
                on Cleveland and the first round of the classifier are both done by hand and checked against
                sklearn. They agree to within 1e-15.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left text-gray-600">
                  <thead className="text-xs text-gray-900 uppercase bg-gray-50 border-b border-gray-200">
                    <tr>
                      <th className="px-4 py-3">Package</th>
                      <th className="px-4 py-3">Used for</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ["pandas, numpy", "Loading the table, the season flags, the residuals and the Newton leaf values"],
                      ["sklearn.ensemble", "GradientBoostingClassifier and GradientBoostingRegressor for the Cleveland example"],
                      ["sklearn.tree", "DecisionTreeRegressor for the rounds done by hand"],
                      ["sklearn.model_selection", "train_test_split, stratified, for the fit / validation split"],
                      ["sklearn.metrics", "log_loss, accuracy_score, confusion_matrix and classification_report"],
                      ["joblib", "Running the 24 tuning fits in parallel"],
                      ["matplotlib, seaborn", "The diagrams, the validation curves and the confusion heatmaps"],
                    ].map((r) => (
                      <tr key={r[0]} className="border-b border-gray-100 last:border-0">
                        <td className="px-4 py-3 font-mono text-xs text-gray-900">{r[0]}</td>
                        <td className="px-4 py-3">{r[1]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-sm text-gray-500 mt-5">
                Running <span className="font-mono text-xs">python code/gradient_boosting.py</span> takes
                several minutes and writes fourteen PNGs into{" "}
                <span className="font-mono text-xs">images/gradient_boosting/</span> and eleven files into{" "}
                <span className="font-mono text-xs">data/clean/</span>. The comparison reads the AdaBoost
                results back in, so run <span className="font-mono text-xs">adaboost.py</span> first.
              </p>
            </div>
          </div>
        </section>

        {/* ---------------------------------------------------------------- results */}
        <section id="results" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">4. Results</h2>
          </div>

          <h3 className="text-2xl font-medium mb-4">Tuning the learning rate, the depth and the number of trees</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-8">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Three settings were tuned together. Four learning rates, 0.05, 0.1, 0.25 and 0.5 and six
                tree depths from 2 to 7, which is 24 combinations. Each one was fit with 800 rounds on the
                11,712 fit days and <span className="font-mono text-xs">staged_predict_proba</span> gave its
                predictions on the validation days after every single round, so one fit gives the whole curve
                and the number of trees comes for free.
              </p>
              <p>
                The settings were picked on validation log loss. Accuracy moves in steps of
                one day out of 2,928 so its curve is jumpy, while log loss also counts how sure the model was
                and moves smoothly. Every curve does the same thing. It falls fast, bottoms out and then turns
                back up as the extra trees start fitting noise.
              </p>
              <p>
                The lowest point of all 24 is a learning rate of 0.1 with depth 5 trees at 138 rounds, a log
                loss of 0.621 and 70.5 percent accuracy on the validation days. The bigger the learning rate
                the sooner the curve bottoms out, 18 rounds at 0.5 against 270 at 0.05 for the same depth, and
                the faster it climbs after. At 0.5 the log loss is already back above where it started by
                around 120 rounds.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/05_validation_curves.png"
              title="Validation log loss and validation error as trees are added"
              caption="depth 5 all four learning rates, 800 rounds each. Left, log loss with each curve's lowest point marked and
              the one that was kept, 138 trees at 0.1, in gold. Right, the same fits as a percentage of validation days wrong.
              The error curve is noiser but it tells the same story and the 0.5 and 0.25 curves end up clearly worse than the two
              smaller rates."
              onZoom={open}
            />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-5 gap-10 items-start mb-16">
            <div className="lg:col-span-3">
              <Figure
                file="images/gradient_boosting/06_tuning_grid.png"
                title="Every combination tried"
                caption="Each cell is the lowest validation log loss for that learning rate and depth, the tree count it came at
                and the validation accuracy there. Darker is better. Depth 5 at 0.1 is the best cell and depths 6 and 7 do not
                beat it so the best setting is inside the grid rather than at its edge."
                onZoom={open}
              />
            </div>
            <div className="lg:col-span-2 space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Depth matters more than it did for AdaBoost. Depth 2 never gets below 0.639 at any learning
                rate and depth 5 gets down to 0.621. A tree of depth 5 can ask five questions in a row, so
                every single tree in the sum can describe a combination like warm and calm and inland. That is
                the same lesson as the stumps on the AdaBoost tab.
              </p>
              <p>
                Going deeper than 5 stops helping. Depth 6 and 7 trees fit the training days so fast that
                they overfit within a few dozen rounds. Which is also why the best tree count keeps dropping as
                the depth goes up, from 697 at depth 2 to 43 at depth 7, all at the same learning rate of 0.1.
              </p>
              <p>
                The accuracies across the grid are pretty close together, almost all between 69.6 and 70.6
                percent. So most reasonable settings land in the same place and the choice is more about
                getting the last half a point.
              </p>
            </div>
          </div>

          <h3 className="text-2xl font-medium mb-4">What too many trees actually does</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-16">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Plotting the fit days and the validation days on the same chart shows the overfitting
                directly. At the chosen learning rate of 0.1 the fit days keep improving the whole way, from
                0.80 down to 0.16 by 800 rounds. The validation days stop improving at 138 and slowly get
                worse after, ending at 0.71. Everything past that dashed line is the model learning things
                about the 11,712 fit days that are not true of other days.
              </p>
              <p>
                At a learning rate of 0.5 the same thing happens much faster and much worse. The fit days get
                to a log loss of 0.003, which is basically perfect and the validation days get to 1.42, which
                is worse than not having a model at all. So a big learning rate can still work but it has to
                be stopped very early and the room for getting that wrong is a lot smaller.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/07_fit_against_validation.png"
              title="Fit days against validation days, two learning rates"
              caption="depth 5. The dashed line is the log loss on the days the trees were built on and the solid line is the
              validation days. The gap between them is overfitting. At 0.1 it opens up slowly and at 0.5 it opens up within the
              first 20 rounds."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">Subsampling and early stopping</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-16">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Two more things were tried at the chosen learning rate and depth.{" "}
                <strong>Subsampling</strong>{" "}gives each tree only a random share of the fit days, which makes the trees less alike, a bit
                like bagging inside boosting. At 0.8 the lowest validation loss was 0.622 at 84 trees and at
                0.5 it was 0.631 at 108, against 0.621 with every day used. So on this data it did not help
                and the final model uses all the rows. The 0.8 curve is almost on top of the full one, which
                says the model is not very sensitive to it either way.
              </p>
              <p>
                <strong>Early stopping</strong>{" "}is sklearn's own way of picking the tree count. It holds
                back its own 20 percent of the training days which are not the validation days used above and stops once
                20 rounds in a row have not improved the loss on them. It kept 153 trees against the 138 the
                validation curve picked. That is close and it is always a bit past the real minimum since it
                has to wait 20 rounds to be sure. Which is a good sign the tree count is not something that only
                works on one particular set of validation days.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/08_subsample_and_early_stopping.png"
              title="Row subsampling and two ways of picking the number of trees"
              caption="Left, the validation log loss at three subsample rates, learning rate 0.1 and depth 5. Right, the chosen
              curve with the tree count from the validation days at 138 and from sklearn's built in early stopping at 153."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">The chosen model on the test set</h3>
          <div className="overflow-x-auto mb-6 bg-white rounded-2xl border border-gray-200 shadow-sm">
            <table className="w-full text-sm text-left text-gray-600">
              <thead className="text-xs text-gray-900 uppercase bg-gray-50 border-b border-gray-200">
                <tr>
                  <th className="px-3 py-3">Model</th>
                  <th className="px-3 py-3">Depth</th>
                  <th className="px-3 py-3">Learning rate</th>
                  <th className="px-3 py-3">Trees</th>
                  <th className="px-3 py-3">Validation</th>
                  <th className="px-3 py-3">Test</th>
                  <th className="px-3 py-3">Notes</th>
                </tr>
              </thead>
              <tbody>
                {FINAL_MODELS.map((r, i) => (
                  <tr key={r[0]} className={`border-b border-gray-100 last:border-0 ${i === 0 ? "bg-blue-50/60" : ""}`}>
                    <td className="px-3 py-3 font-bold text-gray-900">{r[0]}</td>
                    <td className="px-3 py-3">{r[1]}</td>
                    <td className="px-3 py-3">{r[2]}</td>
                    <td className="px-3 py-3">{r[3]}</td>
                    <td className="px-3 py-3">{r[4]}</td>
                    <td className={`px-3 py-3 ${i === 0 ? "font-bold text-blue-700" : ""}`}>{r[5]}</td>
                    <td className="px-3 py-3 text-xs">{r[6]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-sm text-gray-500 mb-10">
            Gradient boosting's validation column is the 2,928 held back training days. AdaBoost and the
            single tree were tuned with 5 fold cross validation on the AdaBoost tab instead, so their column is
            the average of the five folds. Both ways choose the settings without the test set and every number
            in the Test column comes from the same 3,660 days.
          </p>

          <h3 className="text-2xl font-medium mb-4">The confusion matrices</h3>
          <div className="mb-8">
            <Figure
              file="images/gradient_boosting/09_confusion_matrices.png"
              title="Gradient boosting, gradient boosting with the classes balanced and AdaBoost"
              caption="True class down the side and the prediction across the top, on the same 3,660 held out days as every
              model on this site. Look at the bottom right cell of each one, which is the Unhealthy days that were caught: 54 for
              gradient boosting, 157 for the balanced version and 13 for AdaBoost."
              onZoom={open}
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
            {CONFUSIONS.map((c) => (
              <ConfusionTable key={c.title} title={c.title} sub={c.sub} rows={c.rows} accent={c.accent} />
            ))}
          </div>

          <div className="bg-amber-50 border border-amber-200 rounded-2xl p-7 mb-16">
            <p className="text-gray-800 leading-relaxed mb-4 text-justify hyphens-auto">
              <strong>Gradient boosting is the first model on this site to get past 70 percent.</strong>{" "}
              72.0 percent overall, 9 points over answering Moderate every day. It finds 52 percent of the
              Good days, which is the most any accuracy focused model here has managed and 86 percent of the
              Moderate ones. And for once the Unhealthy column is not close to empty. It says Unhealthy 87 times
              and is right 54 of them, so 62 percent of its warnings are real and it finds 24 percent of the
              221 bad days. AdaBoost's best found 6 percent.
            </p>
            <p className="text-gray-800 leading-relaxed mb-4 text-justify hyphens-auto">
              <strong>The balanced version finds the bad days.</strong>{" "}With every class given the same
              total weight and the tree count picked on validation balanced accuracy, it catches 157 of the 221
              Unhealthy days, 71 percent, which is more than any model on any tab so far. The Decision Trees tab's
              balanced tree got 60 percent. The price is that it says Unhealthy 583 times to find those 157, so
              only about one warning in four is real and the overall accuracy drops to 62.2.
            </p>
            <p className="text-gray-800 leading-relaxed text-justify hyphens-auto">
              <strong>So it is basically the same trade as before, just with better numbers on both sides.</strong>{" "}Both versions beat their
              counterparts from earlier tabs at their own job. Which one is better depends on what it is used for.
              A public forecast wants the 72 percent model that does not raise many false alarms and someone with asthma who
              would rather carry an inhaler for nothing than get caught out wants the balanced one.
            </p>
          </div>

          <h3 className="text-2xl font-medium mb-4">What gradient boosting leaned on</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-16">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Feature importance here is how much of the total drop in squared error, across every one of the
                414 trees, came from splits on each column. Mean temperature is on top again at 21.8 percent,
                then longitude at 19.2, wind at 18.1 and latitude at 13.4.
              </p>
              <p>
                The same three things keep coming up on every tab. Heat and calm air are the real weather
                signal and the place, latitude and longitude together at 32.6 percent, is the model learning
                which cities run dirtier. Temperature range at 11.3 percent is higher than it was for AdaBoost.
                A big swing between the low and the high usually means a clear, still day, which is the kind of
                day when polution builds up and the deeper trees seem to be using that in combination with the
                other columns.
              </p>
              <p>
                The season flags are worth less than 10 percent between them. Temperature already says most of
                what the season would, so once a tree has asked about the temperature there is not much left for
                the season to add.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/10_feature_importance.png"
              title="Share of the total improvement, by column"
              caption="Gradient boosting in teal next to the AdaBoost depth 3 model in orange. Both lean on temperature, wind and
              the two location columns. Gradient boosting spreads its importance a little more evenly and leans more on longitude
              and the temperature range and less on latitude."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">Gradient boosting against AdaBoost</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-10">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                <strong>Gradient boosting did best by 3.3 points.</strong>{" "}72.0 percent against 68.7 for
                the best AdaBoost model, on exactly the same 3,660 test days. That is 122 more days classified
                correctly. It is also 4.1 points over the single tree tuned by cross validation and 2.9 over
                Tree 4 from the Decision Trees tab, even though Tree 4 had the advantage of its depth being
                picked on the test set.
              </p>
              <p>
                Three points does not sound like much but every other model on the site has been stuck
                between 65 and 69 percent, so this is the biggest jump since the first tree beat NB.
                And the gain is mostly in the classes that are harder. Against AdaBoost it finds 137 more Good
                days and 41 more Unhealthy days and gives up 56 Moderate ones.
              </p>
              <p>
                The reason probably comes down to how each one corrects itself. AdaBoost only knows whether a day
                was right or wrong. Gradient boosting knows by how much since y - p is bigger for a day the model
                was confidently wrong about than for one it nearly got. So every tree gets a more detailed target
                to learn from. Its trees are also deeper here, depth 5 against 3 and the log loss it is trained on
                rewards getting the probabilities right and not just the final answer.
              </p>
            </div>
            <Figure
              file="images/gradient_boosting/11_model_comparison.png"
              title="Every three class model built so far, on identical test rows"
              caption="Left, test accuracy for every model on the site, with the earlier tabs read back in from their CSV files.
              Purple is the earlier tabs, teal and orange are this tab. Right, recall by class for both gradient boosting models,
              the best AdaBoost model and the single tree tuned by cross validation."
              onZoom={open}
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">Best accuracy so far</p>
              <p className="text-3xl font-medium mb-3 text-blue-700">72.0%</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                Learning rate 0.1, depth 5, 138 rounds, all picked on the validation days. 3.3 points over the
                best AdaBoost and 9 over the baseline.
              </p>
            </div>
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">Most bad days found</p>
              <p className="text-3xl font-medium mb-3 text-emerald-700">157 of 221</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                The balanced version, 71 percent of the Unhealthy test days. The cost is 426 false alarms and
                62.2 percent overall.
              </p>
            </div>
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">Kept vs. allowed</p>
              <p className="text-3xl font-medium mb-3 text-amber-700">138 of 800</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                Rounds kept out of the 800 tried. Running all 800 takes the validation log loss from 0.621 back
                up to 0.713.
              </p>
            </div>
          </div>
        </section>

        {/* ---------------------------------------------------------------- conclusions */}
        <section id="conclusions" className="scroll-mt-40">
          <div className="bg-[#111111] text-gray-300 rounded-3xl px-8 md:px-14 py-14">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight text-white mb-8 max-w-4xl mx-auto">
              5. Conclusions
            </h2>
            <div className="space-y-6 text-lg leading-relaxed font-light max-w-4xl mx-auto text-justify hyphens-auto">
              <p>
                Gradient boosting is the best model on this site so far by a clear margin. 72.0 percent on
                the same test days every other model was scored on, 3.3 points over AdaBoost and 9 over always
                guessing Moderate. Every earlier model landed somewhere between 65 and 69 percent, which had
                started to look like a ceiling for what the weather and the place can say about the air. This tab
                shows it was not quite the ceiling and there was more in these same ten columns than the earlier
                models were picking up.
              </p>
              <p>
                The most useful thing learned here is how it got there. Each new tree was fit to how wrong the model
                still was on each day and not just whether it was wrong and each tree was allowed five questions
                in a row. Deeper trees helped right up to depth 5. So the pattern behind a bad air day really is a
                combination, something like hot and calm and inland and late in the year and it takes a model that
                can describe that kind of combination and then keep refining it to pick it up.
              </p>
              <p>
                The other thing this tab showed about the method itself is that adding more trees does not keep
                helping. The model kept 138 rounds out
                of the 800 it was allowed and every round past that made it worse on new days while making it look
                better on the days it trained on. At a big learning rate the model memorised the training days almost
                perfectly and was worse than having no model at all on anything else. Picking when to stop, on days the model had not
                seen, mattered as much as any other setting.
              </p>
              <p>
                For the health side of the question this is also the first tab with a model that is actually useful
                for warnings. The balanced version caught 157 of the 221 Unhealthy test days, about seven in ten,
                using nothing but the weather forecast, the season and where the city is. It raises a lot of false
                alarms, about three for every real one. But for a person with asthma deciding whether to keep an
                inhaler close or skip a run, catching seven bad days out of ten from a forecast alone is pretty
                valuable and none of the earlier models got close to that.
              </p>
              <p>
                In conclusion, gradient boosting shows the weather and the location of a day carry more warning about
                the air than the simpler models suggested, but still not all of it. Even the best model misses 76
                percent of the bad days when it is tuned for accuracy and the ones it misses are probably the smoke
                and the stagnant spells that do not show up in a single day's weather. XGBoost is the last tab
                and builds its trees the same way as here, so it is the final test of whether there is anything
                left in these columns to find.
              </p>
            </div>
          </div>
        </section>
      </div>

      <Lightbox active={active} onClose={close} />
    </div>
  );
};

export default GradientBoosting;
