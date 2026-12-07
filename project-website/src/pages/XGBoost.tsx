import { FileCode2, Database, ExternalLink } from "lucide-react";
import Figure, { Lightbox } from "../components/Figure";
import { useLightbox } from "../lib/useLightbox";

const REPO = "https://github.com/glenpaulson/air-quality-respiratory-health/blob/main";

const ALL_MODELS = [
  ["Always answer Moderate", "baseline", "63.1%", "0.0%", "100.0%", "0.0%", "-", "2,308"],
  ["Multinomial NB", "Naive Bayes", "65.0%", "37.7%", "84.6%", "0.0%", "-", "2,379"],
  ["Bernoulli NB", "Naive Bayes", "63.7%", "45.6%", "77.0%", "16.7%", "28%", "2,331"],
  ["Tree 4, depth 8", "Decision Trees", "69.2%", "45.0%", "86.2%", "15.4%", "56%", "2,532"],
  ["Tree 3, classes balanced", "Decision Trees", "47.8%", "70.0%", "35.7%", "59.7%", "17%", "1,748"],
  ["Single tree, depth 10 by CV", "AdaBoost", "68.0%", "47.4%", "82.5%", "21.7%", "49%", "2,487"],
  ["Logistic regression, 3 class", "Regression", "65.8%", "26.6%", "91.3%", "0.0%", "-", "2,409"],
  ["AdaBoost, stumps", "AdaBoost", "67.5%", "35.4%", "89.6%", "0.0%", "0%", "2,469"],
  ["AdaBoost, depth 3 trees", "AdaBoost", "68.7%", "40.0%", "88.8%", "5.9%", "62%", "2,515"],
  ["Gradient boosting", "Gradient Boosting", "72.0%", "52.1%", "86.4%", "24.4%", "62%", "2,637"],
  ["Gradient boosting, classes balanced", "Gradient Boosting", "62.2%", "72.9%", "56.1%", "71.0%", "27%", "2,276"],
  ["XGBoost", "XGBoost", "71.7%", "51.6%", "86.5%", "19.5%", "55%", "2,624"],
  ["XGBoost, classes balanced", "XGBoost", "62.3%", "74.8%", "55.4%", "70.6%", "29%", "2,280"],
];

const DATA_FILES = [
  ["air_quality_health_clean.csv", "The input: the full cleaned table from Module 1", "18,300 x 28"],
  ["supervised_features.csv", "The 7 features and the label, with a column saying which half each day landed in", "18,300 x 12"],
  ["xgb_train.csv", "The training set exactly as XGBoost received it, the label as 0 / 1 / 2 and a part column saying fit or validation", "14,640 x 14"],
  ["xgb_test.csv", "The testing set in the same format, never seen during fitting, early stopping or tuning", "3,660 x 13"],
  ["xgb_first_round_by_hand.csv", "The first round done by hand: G, H, the leaf values, the split gain and xgboost's own values", "6 rows"],
  ["xgb_tuning_depth_learning_rate.csv", "Kept round, validation log loss, validation accuracy and leaves for every learning rate and depth", "18 rows"],
  ["xgb_tuning_lambda_gamma.csv", "The same for every lambda and gamma at the chosen learning rate and depth", "25 rows"],
  ["xgb_chosen_validation_curve.csv", "Log loss on the fit and validation days after every round of the chosen settings", "228 rows"],
  ["xgb_feature_importance.csv", "Total gain, weight and total cover for each column", "10 rows"],
  ["xgb_all_models_comparison.csv", "Every supervised model on the site on the same test set", "13 rows"],
];

const CONFUSIONS: { title: string; sub: string; accent: string; rows: (string | number)[][] }[] = [
  {
    title: "XGBoost",
    sub: "71.7% accurate",
    accent: "text-blue-700",
    rows: [
      ["Good", 584, 546, 1],
      ["Moderate", 277, 1997, 34],
      ["Unhealthy", 2, 176, 43],
    ],
  },
  {
    title: "XGBoost, classes balanced",
    sub: "62.3% accurate",
    accent: "text-emerald-700",
    rows: [
      ["Good", 846, 253, 32],
      ["Moderate", 678, 1278, 352],
      ["Unhealthy", 5, 60, 156],
    ],
  },
  {
    title: "Gradient boosting",
    sub: "72.0% accurate",
    accent: "text-orange-700",
    rows: [
      ["Good", 589, 540, 2],
      ["Moderate", 283, 1994, 31],
      ["Unhealthy", 3, 164, 54],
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

const XGBoost = () => {
  const { active, open, close } = useLightbox();

  return (
    <div className="bg-[#EBEBEB] min-h-screen pt-32 pb-24 px-6 text-[#1a1a1a]">
      <div className="max-w-6xl mx-auto">
        {/* ---------------------------------------------------------------- header */}
        <header className="mb-10">
          <p className="text-sm font-bold uppercase tracking-widest text-gray-500 mb-3">
            Supervised Learning
          </p>
          <h1 className="text-4xl md:text-5xl font-medium tracking-tight mb-6">XGBoost</h1>
          <p className="text-xl text-gray-600 leading-relaxed max-w-3xl">
            XGBoost builds trees one after another the same way gradient boosting
            does but it puts a price on every leaf and a pull on every leaf value and it stops on its own once
            new trees stop helping on days it has not seen. Same 14,640 training days, same 3,660 testing days
            and the same question as every other tab.
          </p>
        </header>

        {/* ---------------------------------------------------------------- overview */}
        <section id="overview" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">1. Overview</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 mb-14">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <h3 className="text-xl font-bold text-gray-900">What XGBoost adds on top of gradient boosting</h3>
              <p>
                XGBoost stands for extreme gradient boosting, is the same running sum of small trees
                from the Gradient Boosting tab, where each new tree is fit to what the model still gets wrong. What
                changes is what each tree is trying to make small.
              </p>
              <p>
                Plain gradient boosting only cares about the loss, as in how wrong the predictions are. XGBoost adds
                two penalties to it, so the thing every tree is built to make small is the{" "}
                <strong>regularized objective</strong>, loss + gamma x T + 1/2 x lambda x the sum of w squared. T
                is the number of leaves in the tree and w is the value each leaf adds to the score.
              </p>
              <p>
                <strong>Gamma</strong>{" "}is a price on every leaf. A split only gets made if it improves the loss
                by more than gamma, so a bigger gamma means fewer and smaller trees. <strong>Lambda</strong>{" "}is a
                pull on every leaf value back towards 0, so no single leaf can push the score too far on its own.
                Both of them are there to stop the trees from describing the noise
                in the training days.
              </p>
              <p>
                The third thing is <strong>early stopping</strong>. Instead of fitting a fixed number of rounds and
                looking at the curve afterwards, XGBoost scores a validation set after every round and stops by
                itself if the validation loss has not improved for a set number of rounds in a row, 50 here. It
                then keeps the best round and not the last one.
              </p>
            </div>

            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <h3 className="text-xl font-bold text-gray-900">How a leaf gets its value</h3>
              <p>
                XGBoost uses two numbers for every day. The gradient g = p - y, which is the same thing gradient
                boosting fits and the hessian h, the second derivative, which for this loss is 2 p (1 - p) and says
                how curved the loss is at that day. In a leaf they get added up into G and H.
              </p>
              <p>
                The best value for a leaf then works out to{" "}
                <span className="font-mono text-xs">w = -G / (H + lambda)</span>. Without lambda it is just one
                Newton step, gradient over curvature, the same idea sklearn used for its leaves on the Gradient
                Boosting tab. With lambda the bottom of the fraction gets bigger and the step gets smaller.
              </p>
              <p>
                And that pull is not the same for every leaf. H grows with the number of days in the leaf, so for a
                leaf with thousands of days lambda barely matters. For a leaf built on only a handful of days lambda
                is a big share of H + lambda and its value gets cut a lot. Which is exactly the kind of leaf that is
                most likely to be noise.
              </p>
              <p>
                The same numbers decide whether a split happens at all. The gain of a split is how much better the
                two new leaves are than the one they came from, worked out from G and H, minus gamma. If that comes
                out below 0 the split is not made, so gamma prunes the tree while it is growing rather than
                afterwards.
              </p>
            </div>
          </div>

          <div className="mb-14">
            <Figure
              file="images/xgboost/00_concept_regularized_objective.png"
              title="The regularized objective and what lambda does to a leaf"
              caption="Left, the objective XGBoost minimises and the two formulas that come out of it, the best value for a leaf
              and the gain of a split. Right, four real leaves from the first Unhealthy tree, from 17 days up to 6,297. Each line
              is that leaf's value as lambda goes up, as a percent of its value with no penalty. At lambda = 20 the 6,297 day leaf
              keeps about 97 percen of its value and the 17 day leaf keeps under 10 percent."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">The first round by hand and gamma pruning</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-14">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                The script does the first round of the real three class model by hand, one stump per class with
                lambda = 1. Every day starts at the class shares, 30.9 percent Good, 63.1 Moderate and 6.0
                Unhealthy, the same starting point gradient boosting used. Then G and H get added up on each side
                of the split.
              </p>
              <p>
                The three trees pick the same questions as on the Gradient Boosting tab. Wind at 15.95 km/h for
                Good, wind at 18.25 for Moderate and temperature at 24.25 C for Unhealthy. On the hot side of the
                Unhealthy tree G is -239.4 and H is 326.1, so the leaf is 239.4 / (326.1 + 1) = +0.732 and that
                matches xgboost's own tree. It is about three quarters of sklearn's +0.979 for the same leaf since
                the two libraries scale the hessian a little differently, but the split is identical.
              </p>
              <p>
                The right side of the figure shows gamma pruning on the real tuned model. At gamma 0 the kept trees
                have 39,437 leaves between them. At gamma 5 they have 4,144, about a tenth. Validation accuracy
                drops from 71.0 to 69.5 percent at the same time, so on this data the pruning took away more real
                pattern than noise.
              </p>
            </div>
            <Figure
              file="images/xgboost/00_concept_gain_and_gamma.png"
              title="Leaf values and split gains by hand and gamma taking leaves away"
              caption="Left, the first round worked by hand: G and H on each side of each class's split, the leaf value -G / (H + 1)
              next to the one xgboost stored and the split gain gamma would have to beat. Right, the total number of leaves in the
              kept trees and the validation accuracy as gamma goes from 0 to 5, at the chosen learning rate and depth."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">Early stopping</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Early stopping helps to decide the number of rounds. The model is given a ceiling of 3,000 rounds
                and the validation days to watch. After every round it scores them and the moment 50 rounds in a
                row have gone by without a new best validation loss it stops and goes back to the best one.
              </p>
              <p>
                On the chosen settings the validation loss was lowest at round 178. It then waited out its 50
                rounds, the shaded part of the figure, saw nothing better and stopped at 228. Over the same rounds
                the loss on the fit days kept going down the whole time, from 0.81 to under 0.40, which is the same
                picture as on the Gradient Boosting tab. The fit days always look better with more trees, so they
                can never be the ones used to decide when to stop.
              </p>
              <p>
                It also saves a lot of time. Every setting tried stopped before 850 rounds and most of them well before,
                instead of running all 3,000.
              </p>
            </div>
            <Figure
              file="images/xgboost/09_early_stopping_chosen.png"
              title="Early stopping on the chosen settings"
              caption="The dashed line is the log loss on the fit days, the solid line on the validation days. The best validation
              round, 178, is the one kept. The shaded part is the 50 rounds it waited to make sure nothing better was coming."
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
            <span className="font-mono text-xs">aqi_class3</span>, Good at a daily AQI of 50 or under, Moderate from
            51 to 100 and Unhealthy above 100. The six pollutant columns the AQI is worked out from are still left
            out to avoid target leakage, so the model only gets the weather, the place and the season.
          </p>

          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7 mb-10">
            <h3 className="font-bold text-gray-900 mb-3">Turning everything into numbers</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8 text-gray-700">
              <div>
                <p className="font-bold text-gray-900 mb-2">Season, the one categorical column</p>
                <p className="text-sm leading-relaxed">
                  XGBoost only reads numbers. Season is text, so it gets one hot encoded into is_Winter, is_Spring,
                  is_Summer and is_Fall, with exactly one of them set to 1 on every day. Just numbering the seasons
                  1 to 4 would tell the model Fall is somehow four times Winter, so flags are the safer way.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">The label as 0, 1 and 2</p>
                <p className="text-sm leading-relaxed">
                  XGBoost also wants the classes as whole numbers starting at 0. So Good = 0, Moderate = 1 and
                  Unhealthy = 2. The order does not mean anything to the model, it is just a name for each class.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">The other six columns as they are</p>
                <p className="text-sm leading-relaxed">
                  temp_mean, temp_range, precip, wind, latitude and longitude, already numbers. Nothing is binned
                  or standardised since a tree only ever compares one column against one threshold.
                </p>
              </div>
              <div>
                <p className="font-bold text-gray-900 mb-2">Fit, validation and test</p>
                <p className="text-sm leading-relaxed">
                  The exact same three parts as the Gradient Boosting tab, same seed and the script checks the
                  days match. 11,712 fit days build the trees, 2,928 validation days are what early stopping watches
                  and what the settings are picked on and the 3,660 test days are only used at the end.
                </p>
              </div>
            </div>
          </div>

          <div className="space-y-8 mb-12">
            <Figure
              file="images/xgboost/01_before_raw.png"
              title="Before, the cleaned daily table from Module 1"
              caption="The same starting point as every other tab. season and aqi_class3 are both text, which XGBoost cannot read
              as they are. us_aqi_max is only shown so the label next to it is readable."
              onZoom={open}
            />
            <Figure
              file="images/xgboost/02_numeric_step.png"
              title="The numeric step on its own"
              caption="Two training days from each season. The season text turns into four 0 / 1 columns with a single 1 in each
              row and the class name on the right turns into its label number, Good = 0, Moderate = 1 and Unhealthy = 2."
              onZoom={open}
            />
            <Figure
              file="images/xgboost/03_training_sample.png"
              title="The training set, a sample of it"
              caption="The first six of the 14,640 training days as XGBoost receives them. Ten numeric columns, the label as a number
              and a part column saying if the day builds the trees or is used for early stopping and picking the settings. city and
              date are only kept for reading and are dropped before fitting."
              onZoom={open}
            />
            <Figure
              file="images/xgboost/04_test_sample.png"
              title="The testing set, a sample of it"
              caption="The first six of the 3,660 test days in exactly the same format. These are the same test days as every other
              supervised tab and none of them are fit or validation days."
              onZoom={open}
            />
            <Figure
              file="images/xgboost/05_fit_validation_test.png"
              title="Fit, validation and test, three parts with no day in more than one"
              caption="Left, the sizes of the three parts. Right, stratifying keeps 30.9 / 63.1 / 6.0 percent of Good, Moderate and
              Unhealthy in all three, so the rare Unhealthy days are spread evenly."
              onZoom={open}
            />
          </div>

          <div className="bg-amber-50 border border-amber-200 rounded-2xl p-7 mb-10">
            <h3 className="font-bold text-gray-900 mb-3">Why the parts have to be disjoint</h3>
            <p className="text-gray-800 leading-relaxed mb-4 text-justify hyphens-auto">
              The test set is there to say how well the model does on days it has never seen. Any day that was also
              a fit day would have been learned already and would make the score look better than it really is.
              The script confirms 0 days are shared between fit and validation and the shared split already confirms
              0 between training and test.
            </p>
            <p className="text-gray-800 leading-relaxed text-justify hyphens-auto">
              Early stopping makes the validation part even more important. The validation days decide when the
              model stops, so in a way the model has looked at them. If early stopping watched the test days the test
              score would be flattering, since the model would have been stopped exactly where it happened to do best
              on them. So early stopping and every setting use the validation days only and the test days get used
              once, at the very end.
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
              <span className="font-mono text-xs">xgb_train.csv</span> holds the same days and the same fit /
              validation parts as <span className="font-mono text-xs">gb_train.csv</span>, with the label as a number.{" "}
              <span className="font-mono text-xs">xgb_test.csv</span> is the same test set as every other tab.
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
                href={`${REPO}/code/xgboost_model.py`}
                target="_blank"
                rel="noopener noreferrer"
                className="bg-[#111111] text-white rounded-2xl p-8 hover:bg-[#1f1f1f] transition-colors flex flex-col justify-between flex-1"
              >
                <div>
                  <FileCode2 size={30} className="text-gray-500 mb-4" />
                  <h3 className="text-xl font-bold mb-2 font-mono">xgboost_model.py</h3>
                  <p className="text-gray-400 text-sm leading-relaxed">
                    The first round by hand, the early stopped tuning of learning rate, depth, lambda and gamma, the
                    final fit, the all models table and every figure on this page.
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
                  The shared feature list, label and 80 / 20 split, imported by this script and by every other
                  supervised script so they all see the same rows.
                </p>
                <span className="inline-flex items-center gap-2 text-sm font-medium mt-4 text-blue-600">
                  View on GitHub <ExternalLink size={15} />
                </span>
              </a>
            </div>
            <div className="lg:col-span-2 bg-white rounded-2xl border border-gray-200 shadow-sm p-8">
              <h3 className="text-xl font-bold text-gray-900 mb-4">Language and packages</h3>
              <p className="text-gray-700 leading-relaxed mb-6">
                Python 3.13 and the xgboost package, run from the same cleaned CSV as every other tab. The script is
                called <span className="font-mono text-xs">xgboost_model.py</span> and not xgboost.py since a file with
                that name would hide the real xgboost package when it gets imported.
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
                      ["xgboost", "XGBClassifier with early_stopping_rounds and an eval_set and the tree dump for the by hand check"],
                      ["pandas, numpy", "Loading the table, the season flags, the label numbers and the G, H and gain arithmetic"],
                      ["sklearn.model_selection", "train_test_split, stratified, for the fit / validation split"],
                      ["sklearn.metrics", "accuracy_score, confusion_matrix and classification_report"],
                      ["matplotlib, seaborn", "The diagrams, the validation curves, the heatmaps and the comparison"],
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
                Running <span className="font-mono text-xs">python code/xgboost_model.py</span> takes about two
                minutes and writes fifteen PNGs into <span className="font-mono text-xs">images/xgboost/</span> and
                ten files into <span className="font-mono text-xs">data/clean/</span>. The all models table reads
                every earlier tab's confusion matrix back in, so those scripts need to have been run first.
              </p>
            </div>
          </div>
        </section>

        {/* ---------------------------------------------------------------- results */}
        <section id="results" className="scroll-mt-40 mb-24">
          <div className="border-b border-gray-300 pb-4 mb-10">
            <h2 className="text-3xl md:text-4xl font-medium tracking-tight">4. Results</h2>
          </div>

          <h3 className="text-2xl font-medium mb-4">Settings 1 and 2: learning rate and depth</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-8">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                Three learning rates, 0.05, 0.1 and 0.3 and six depths from 3 to 8, which is 18 combinations. Every
                one of them was fit on the 11,712 fit days with early stopping on the validation days, so each one
                picks its own number of rounds. The settings were then picked on the validation log loss at the kept
                round, since it moves more smoothly than accuracy.
              </p>
              <p>
                The best was a learning rate of 0.05 with depth 7 trees, which stopped at 178 rounds with a validation
                log loss of 0.617 and a validation accuracy of 71.0 percent. That is the highest validation accuracy
                of any model on the site, but only just. The whole grid runs from 69.8 to 71.0 percent, so most
                reasonable settings land in the same place.
              </p>
              <p>
                The learning rate mostly changes how long it takes to get there. At depth 7 the 0.3 curve bottoms out
                at 31 rounds, 0.1 at 80 and 0.05 at 178. The smallest rate ends up a little lower, the same pattern
                as on the Gradient Boosting tab.
              </p>
            </div>
            <Figure
              file="images/xgboost/06_validation_curves.png"
              title="Validation log loss and validation accuracy as rounds are added"
              caption="Depth 7, three learning rates. Each curve stops 50 rounds after its best round, which is marked with a dot.
              Left, the validation log loss. Right, the validation accuracy for the same fits. Every rate climbs well above the 63.1
              percent from always answering Moderate withi the first 20 or so rounds."
              onZoom={open}
            />
          </div>
          <div className="mb-16">
            <Figure
              file="images/xgboost/07_tuning_depth_learning_rate.png"
              title="How validation accuracy and log loss change across learning rate and depth"
              caption="Each cell is one setting, early stopped on the validation days, with the round it kept. Left, the validation
              accuracy. Right, the validation log loss, which is what the setting was picked on. Darker is better on both. The best
              log loss and the best accuracy land on the same cell, learning rate 0.05 and depth 7."
              onZoom={open}
            />
          </div>

          <h3 className="text-2xl font-medium mb-4">Settings 3 and 4: the two penalties</h3>
          <div className="grid grid-cols-1 lg:grid-cols-5 gap-10 items-start mb-16">
            <div className="lg:col-span-2 space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                At learning rate 0.05 and depth 7, five values of lambda and five of gamma were tried, 25 more fits,
                all early stopped the same way.
              </p>
              <p>
                <strong>Gamma hurt.</strong>{" "}Every step up in gamma made the validation loss worse. At gamma 5
                the trees have about a tenth of the leaves and the validation accuracy drops to between 68.9 and 69.8
                percent. The splits being pruned were mostly real ones, which makes sense since the weather signal
                here is made of a lot of small effects and gamma throws the small ones away first.
              </p>
              <p>
                <strong>Lambda barely mattered.</strong>{" "}With gamma at 0 the validation loss only moves between
                0.617 and 0.621 across all five lambdas. A bigger lambda makes every step smaller, so the model just
                runs longer to make up for it, 178 rounds at lambda 1 and 368 at lambda 50 and ends up in about the
                same place.
              </p>
              <p>
                So the settings that came out best were lambda 1 and gamma 0, which are XGBoost's own defaults. With
                10 columns and 11,712 days there is not a lot of room to overfit once early stopping is already doing
                its job.
              </p>
            </div>
            <div className="lg:col-span-3">
              <Figure
                file="images/xgboost/08_tuning_lambda_gamma.png"
                title="Validation accuracy, log loss and tree size across lambda and gamma"
                caption="Rows are lambda, columns are gamma. Left, validation accuracy. Middle, validation log loss. Right, the total
                number of leaves in the kept trees. Accuracy and loss both get worse from left to right as gamma prunes away leaves,
                while going down a column changes very little."
                onZoom={open}
              />
            </div>
          </div>

          <h3 className="text-2xl font-medium mb-4">The confusion matrices and the accuracy</h3>
          <p className="text-gray-700 leading-relaxed max-w-4xl mb-8 text-justify hyphens-auto">
            Once the settings were fixed the model was fit one more time on all 14,640 training days with 178 rounds,
            the same way gradient boosting and AdaBoost were refit and then scored once on the 3,660 test days. A
            second version with every class given the same total weight was early stopped on the weighted validation
            loss, kept 114 rounds and was refit the same way.
          </p>

          <div className="mb-8">
            <Figure
              file="images/xgboost/10_confusion_matrices.png"
              title="XGBoost, XGBoost with the classes balanced and gradient boosting"
              caption="True class down the side and the prediction across the top, on the same 3,660 held out days as every model
              on the site. The bottom right cell of each one is the Unhealthy days that were caught: 43 for XGBoost, 156 for the
              balanced version and 54 for gradient boosting."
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
              <strong>XGBoost scores 71.7 percent.</strong>{" "}8.6 points over always answering Moderate. It finds 52
              percent of the Good days and 87 percent of the Moderate ones, nearly the same as gradient boosting. The
              difference is in the Unhealthy column. It says Unhealthy 78 times and is right 43 of them, so 55 percent
              of its warnings are real and it finds 19 percent of the 221 bad days, against 54 found by gradient
              boosting.
            </p>
            <p className="text-gray-800 leading-relaxed mb-4 text-justify hyphens-auto">
              <strong>The balanced version finds 156 of the 221 bad days.</strong>{" "}That is 71 percent, one fewer than
              balanced gradient boosting, but it gets there with fewer false alarms. It says Unhealthy 540 times against
              583, so 29 percent of its warnings are real against 27. Overall accuracy is 62.3 against 62.2.
            </p>
            <p className="text-gray-800 leading-relaxed text-justify hyphens-auto">
              <strong>So the two boosting libraries end up almost on top of each other.</strong>{" "}Plain gradient boosting
              is 13 days better on accuracy and XGBoost is a little more careful with its warnings when the classes are
              balanced. On 3,660 test days that is a gap of well under one percent either way.
            </p>
          </div>

          <h3 className="text-2xl font-medium mb-4">Feature importance</h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-16">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                XGBoost can count importance in three ways. Total gain is how much each column improved the loss
                across every split it was used in, which is the closest to the importance on the other tabs. Weight is
                just how many times a column was split on and total cover is how many training days those splits
                touched.
              </p>
              <p>
                By total gain mean temperature is on top at 23.6 percent, then longitude at 17.0, wind at 16.9 and
                latitude at 14.9. That is the same top four as gradient boosting and close to the same order. Latitude
                and longitude together are 31.9 percent, so about a third of the model is once again the place and not
                the weather.
              </p>
              <p>
                There is one thing to watch with XGBoost here. Its plain "gain" setting is the <em>average</em>{" "}gain
                per split and not the total and on that measure is_Fall came out on top at 20 percent. Not because it
                matters most but because it is split on rarely and makes a big difference the few times it is. Total
                gain fixes that and puts the four season flags together at about 7 percent, which matches every other
                tab.
              </p>
            </div>
            <Figure
              file="images/xgboost/11_feature_importance.png"
              title="Feature importance three ways"
              caption="Left, total gain for each column, scaled to add up to 100. Right, weight, the number of splits and total cover,
              the number of days those splits touched. Temperature range is split on a lot by weight, 18.7 percent, but each of those
              splits does less, which is why it is fifth by gain."
              onZoom={open}
            />
          </div>

          {/* ---------- every model */}
          <h3 className="text-2xl font-medium mb-4">Every supervised model on the site, on the same test set</h3>
          <p className="text-gray-700 leading-relaxed max-w-4xl mb-6 text-justify hyphens-auto">
            Every row below was scored on the same 3,660 test days, from the same 80 / 20 split, with the same ten
            columns of weather, place and season. Each one is read back in from its own tab's confusion matrix file
            so nothing is retyped. "Unhealthy calls right" is the share of a model's Unhealthy warnings that were
            real and the last column is the number of test days it got right.
          </p>
          <div className="overflow-x-auto mb-6 bg-white rounded-2xl border border-gray-200 shadow-sm">
            <table className="w-full text-sm text-left text-gray-600">
              <thead className="text-xs text-gray-900 uppercase bg-gray-50 border-b border-gray-200">
                <tr>
                  <th className="px-3 py-3">Model</th>
                  <th className="px-3 py-3">Tab</th>
                  <th className="px-3 py-3">Test accuracy</th>
                  <th className="px-3 py-3">Good found</th>
                  <th className="px-3 py-3">Moderate found</th>
                  <th className="px-3 py-3">Unhealthy found</th>
                  <th className="px-3 py-3">Unhealthy calls right</th>
                  <th className="px-3 py-3">Days right</th>
                </tr>
              </thead>
              <tbody>
                {ALL_MODELS.map((r) => (
                  <tr
                    key={r[0]}
                    className={`border-b border-gray-100 last:border-0 ${r[0] === "Gradient boosting" ? "bg-teal-50/60" : r[0] === "XGBoost" ? "bg-blue-50/60" : ""}`}
                  >
                    <td className="px-3 py-3 font-bold text-gray-900">{r[0]}</td>
                    <td className="px-3 py-3 text-xs">{r[1]}</td>
                    <td className={`px-3 py-3 ${r[0] === "Gradient boosting" ? "font-bold text-teal-700" : ""}`}>{r[2]}</td>
                    <td className="px-3 py-3">{r[3]}</td>
                    <td className="px-3 py-3">{r[4]}</td>
                    <td className={`px-3 py-3 ${r[5] === "71.0%" ? "font-bold text-emerald-700" : ""}`}>{r[5]}</td>
                    <td className="px-3 py-3">{r[6]}</td>
                    <td className="px-3 py-3">{r[7]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-sm text-gray-500 mb-10">
            Tree 4's depth was picked by looking at the test set on the Decision Trees tab, so its 69.2 percent is a
            little flattering. The single tree tuned by cross validation is the fair version of it. The logistic
            regression row is the three class version from the Regression tab, since the Good against Not Good one
            answers a different question.
          </p>

          <div className="mb-10">
            <Figure
              file="images/xgboost/12_all_models.png"
              title="Every supervised model, accuracy and finding the bad days"
              caption="Left, test accuracy for all 13 rows, sorted. Right, accuracy against the share of the 221 Unhealthy days each
              model found. The accurate models sit bottom right and the balanced ones top left. No model gets close to the top
              right corner."
              onZoom={open}
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 items-start mb-10">
            <div className="space-y-5 text-gray-700 leading-relaxed text-justify hyphens-auto">
              <p>
                <strong>Gradient boosting did best, by 0.4 points over XGBoost.</strong>{" "}72.0 percent against 71.7,
                which is 2,637 test days right against 2,624, a difference of 13 days. Both of them are well clear of
                everything else. Gradient boosting is 2.9 points over Tree 4, 3.3 over the best AdaBoost, 6.2 over
                logistic regression, about 7 over the best NB and 9.0 over always answering Moderate.
              </p>
              <p>
                The gap between the two boosting models is small enough that it could easily flip on a different set
                of test days. The gap between the boosting models and everything else is not. Every model that cannot
                combine columns, NB, logistic regression and AdaBoost with stumps, is stuck between 63 and 68 percent
                and the models that can build deep trees one after another are at 72.
              </p>
              <p>
                <strong>For finding the bad days the balanced boosting models are best.</strong>{" "}Gradient boosting
                balanced finds 71.0 percent of the Unhealthy days and XGBoost balanced 70.6, both well over the 59.7 of
                the balanced tree from the Decision Trees tab and with much better overall accuracy, 62 percent
                against 48.
              </p>
            </div>
            <Figure
              file="images/xgboost/13_all_models_table.png"
              title="The same table as a picture"
              caption="Exactly the numbers in the table above, as the script wrote them out, for anyone reading the
              xgb_all_models_comparison.csv file instead of the page."
              onZoom={open}
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">XGBoost on test</p>
              <p className="text-3xl font-medium mb-3 text-blue-700">71.7%</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                Learning rate 0.05, depth 7, lambda 1, gamma 0, 178 rounds from early stopping. 0.4 points behind
                gradient boosting.
              </p>
            </div>
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">Best on the site</p>
              <p className="text-3xl font-medium mb-3 text-teal-700">72.0%</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                Gradient boosting, 13 test days ahead of XGBoost and 9 points over the baseline.
              </p>
            </div>
            <div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-7">
              <p className="text-xs font-bold uppercase tracking-widest text-gray-400 mb-3">Most bad days found</p>
              <p className="text-3xl font-medium mb-3 text-emerald-700">157 of 221</p>
              <p className="text-gray-600 text-sm leading-relaxed">
                Gradient boosting balanced, with XGBoost balanced one behind at 156 and fewer false alarms.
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
                XGBoost landed right next to gradient boosting, 71.7 percent against
                72.0 on the same test days. The extra things XGBoost brings, the price on leaves, the pull on leaf
                values and the built in early stopping, did not move the result past what a carefully tuned gradient
                boosting model already got. The best penalties turned out to be XGBoost's own defaults and pruning
                harder only made it worse.
              </p>
              <p>
                That is more about the data than about XGBoost. The weather signal in these ten columns is
                made of a lot of small effects that only add up when they come together, hot and calm and dry and
                inland. Gamma basically throws those small splits away first. And with 11,712 days and only
                ten columns, early stopping was already enough to keep the trees from memorising the training days.
              </p>
              <p>
                Putting every model on the site into one table makes the main lesson of the whole project pretty clear.
                The models that can only look at one column at a time, NB, logistic regression and AdaBoost with stumps,
                are all stuck between 63 and 68 percent. The models that build deep trees one after another, each one fixing
                what the last left behind, get to 72. Which basically means a bad air day happens when several things in the
                weather line up together.
              </p>
              <p>
                For the health side the most useful results on the whole site are the two balanced boosting models. Both
                catch about seven out of every ten Unhealthy days using only the weather, the season and where the city is.
                They also raise about three false alarms for every real one, so they would work as a heads up for someone
                with astma deciding whether to keep an inhaler close but not really as a public alert.
              </p>
              <p>
                In conclusion the ceiling for these columns looks like it is somewhere around 72 percent, about nine points
                better than guessing. Two very different libraries tuned separately both stopped at the same place, which
                pretty much says that is all these ten columns can give. What is missing is probably the things that
                do not show up in one day's weather at all, like wildfire smoke drifting in, a stagnant spell that builds up
                over several days or local traffic and industry and those would be the next things to add.
              </p>
            </div>
          </div>
        </section>
      </div>

      <Lightbox active={active} onClose={close} />
    </div>
  );
};

export default XGBoost;
