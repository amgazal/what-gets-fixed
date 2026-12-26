"""python scripts/analyze.py path/to/gitbugs"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import CHECKLIST, adjusted, by_essentials, essentials, features, models, topics  # noqa: E402
from reports import load, without_checklist  # noqa: E402

DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000


def main(folder):
    rng = np.random.default_rng(7)
    everyone, counts = load(folder)
    everyone["year"] = everyone.created.dt.year
    data = everyone[~everyone.duplicate].reset_index(drop=True)
    out = {"counts": counts, "fixed_share": data.fixed.mean(), "fixed": int(data.fixed.sum())}

    # 1. The main question: do reports with more of the essentials get fixed more, like with like?
    topic = topics(data.text.map(without_checklist))
    point = by_essentials(data, topic)
    boot = np.array([by_essentials(data, topic, rng.integers(0, len(data), len(data))) for _ in range(DRAWS)])
    count = essentials(data).clip(max=3)
    pd.DataFrame([dict(essentials=k, reports=int((count == k).sum()), fixed=int(data.fixed[count == k].sum()), raw=data.fixed[count == k].mean(),
                       adjusted=point[k], low=np.quantile(boot[:, k], .025), high=np.quantile(boot[:, k], .975)) for k in range(4)]
                 ).to_csv(ROOT / "reports/essentials.csv", index=False, float_format="%.4f")
    out["odds_per_essential"] = dict(estimate=point[4], low=np.quantile(boot[:, 4], .025), high=np.quantile(boot[:, 4], .975))
    # The same answer must survive other reasonable choices.
    checks = {}
    kept = everyone.reset_index(drop=True)
    checks["Counting repeats of known problems as not fixed"] = by_essentials(kept, topics(kept.text.map(without_checklist)))[4]
    for product in ("Firefox", "Thunderbird"):
        part = data[data["product"] == product].reset_index(drop=True)
        checks[product + " only"] = by_essentials(part, topics(part.text.map(without_checklist)))[4]
    for label, part in (("2020 and 2021", data[data.year <= 2021]), ("2022 to 2024", data[data.year >= 2022])):
        part = part.reset_index(drop=True)
        checks[label] = by_essentials(part, topics(part.text.map(without_checklist)))[4]
    checks["Without holding the topic the same"] = by_essentials(data, topic * 0)[4]
    out["odds_per_essential_other_choices"] = checks
    # What the topic does to one item when it is measured from the same words as that item.
    out["started_change_if_topic_shares_its_words"] = 100 * float(np.diff(adjusted(data, topics(data.text))[0]["started"])[0])

    # 2. Then each item on its own. These are eleven separate looks, so treat them as hints.
    estimate, lengths = adjusted(data, topic)
    draws = [adjusted(data, topic, rng.integers(0, len(data), len(data))) for _ in range(DRAWS)]
    repeat = everyone.reset_index(drop=True)
    with_repeats, _ = adjusted(repeat, topics(repeat.text.map(without_checklist)))
    rows = []
    for name in CHECKLIST:
        has = data[name]
        diff = np.array([d[0][name][1] - d[0][name][0] for d in draws]) * 100
        ratio = np.array([d[0][name][1] / d[0][name][0] for d in draws])
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        rows.append(dict(item=name, share=has.mean(), n=int(has.sum()), raw_without=data.fixed[~has].mean(), raw_with=data.fixed[has].mean(),
                         without=estimate[name][0], **{"with": estimate[name][1]},
                         change=100 * (estimate[name][1] - estimate[name][0]), low=np.quantile(diff, .025), high=np.quantile(diff, .975),
                         ratio=estimate[name][1] / estimate[name][0], ratio_low=np.quantile(ratio, .025), ratio_high=np.quantile(ratio, .975),
                         p=max(p, 1 / DRAWS), change_counting_repeats=100 * (with_repeats[name][1] - with_repeats[name][0])))
    table = pd.DataFrame(rows).sort_values("change", ascending=False)
    # Eleven looks at the data give luck eleven chances, so ask more of each one (Holm).
    order, worst = table.p.sort_values(), 0
    for i, (index, p) in enumerate(order.items()):
        worst = max(worst, min(1, p * (len(order) - i)))
        table.loc[index, "p_holm"] = worst
    table.to_csv(ROOT / "reports/checklist.csv", index=False, float_format="%.4f")
    pd.DataFrame([dict(words=n, rate=v, low=np.quantile([d[1][n] for d in draws], .025), high=np.quantile([d[1][n] for d in draws], .975))
                  for n, v in lengths.items()]).to_csv(ROOT / "reports/length.csv", index=False, float_format="%.4f")
    bins = pd.cut(data.words, [0, 25, 50, 100, 200, 400, 10**6], labels=["5 to 25", "26 to 50", "51 to 100", "101 to 200", "201 to 400", "over 400"])
    data.groupby(bins, observed=True).fixed.agg(["size", "mean"]).to_csv(ROOT / "reports/length_raw.csv", float_format="%.4f")

    # 3. Could you have told on the day? Learn from reports whose year was over, then face later ones.
    full = pd.concat([data, features(data)[["length", "length2"]]], axis=1)
    scores = []
    for start, end in (("2022-01-01", "2023-01-01"), ("2023-01-01", "2024-03-05")):
        s = pd.Timestamp(start, tz="UTC")
        train = full[full.created < s - pd.Timedelta(days=365)]
        test = full[(full.created >= s) & (full.created < pd.Timestamp(end, tz="UTC"))]
        y, preds = test.fixed.to_numpy(), {}
        for name, model in models().items():
            preds[name] = model.fit(train, train.fixed).predict_proba(test)[:, 1]
        picks = [rng.integers(0, len(y), len(y)) for _ in range(DRAWS)]
        for name, pred in preds.items():
            boot = [roc_auc_score(y[i], pred[i]) for i in picks]
            gain = [roc_auc_score(y[i], pred[i]) - roc_auc_score(y[i], preds["Length only"][i]) for i in picks]
            top = np.argsort(-pred)[: len(y) // 5]
            scores.append(dict(tested_on=start[:4] + ("" if end.endswith("01-01") else " to March 2024"), model=name, learned_from=len(train), reports=len(y), fixed=int(y.sum()),
                               auc=roc_auc_score(y, pred), auc_low=np.quantile(boot, .025), auc_high=np.quantile(boot, .975),
                               gain_low=np.quantile(gain, .025), gain_high=np.quantile(gain, .975),
                               average_precision=average_precision_score(y, pred), found_in_top_fifth=y[top].sum() / y.sum(),
                               predicted=pred.mean(), actual=y.mean()))
    pd.DataFrame(scores).to_csv(ROOT / "reports/forecasts.csv", index=False, float_format="%.4f")

    # 4. The words that lean each way, from the model that reads everything.
    words = models()["Every word"].fit(full, full.fixed)
    names = words[0].get_feature_names_out()
    order = np.argsort(words[-1].coef_[0])
    out["words_for"], out["words_against"] = [n[3:] for n in names[order[::-1][:40]]], [n[3:] for n in names[order[:40]]]
    out["outcomes"] = data.outcome.value_counts().to_dict()
    out["median_words"] = float(data.words.median())
    (ROOT / "reports/summary.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    print(table.to_string()); print(pd.read_csv(ROOT / "reports/length.csv")); print(pd.read_csv(ROOT / "reports/length_raw.csv")); print(pd.DataFrame(scores).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
