# What Gets Fixed?

**When something breaks and you report it, does explaining it well change whether it gets fixed?**

I work at a campus IT desk, where help often starts with the same struggle: explaining what went wrong. I built [Resolve](https://github.com/amgazal/Resolve), a help desk that pulls the useful details out of people one question at a time. Resolve assumes those details matter. This project checks that assumption on 9,455 real bug reports.

Read the write-up and try it on your own words at **[amgazal.com/projects/what-gets-fixed](https://amgazal.com/projects/what-gets-fixed/)**.

## What I found

1. **Useful details help.** Reports with none of the five details a developer needs were fixed about 9 times in 100. With two of them, it was about 13. Each additional detail went with about 23% higher odds of a fix (95% interval 12% to 36%).
2. **Writing more doesn't.** A 30-word report did as well as a 240-word one.
3. **What's broken matters more.** A model that knows a report's details, habits and length can barely rank new ones. One that reads every word does much better, because it can tell what the problem is about.

![Fix rates by number of useful details and by length](figures/essentials_and_length.png)

So the assumption holds, and the effect is modest. Asking good questions is worth it, and it won't rescue a problem nobody is working on.

## The data

[GitBugs](https://github.com/av9ash/gitbugs) collects public bug reports from Mozilla and others. I used Firefox and Thunderbird, from January 2020 to March 2024, so that every report had a full year to be fixed.

| Step | Reports left |
| --- | ---: |
| Firefox and Thunderbird reports | 40,016 |
| Sent through Mozilla's guided form, which is what the public sees | 16,199 |
| Old enough to have had a full year | 13,806 |
| At least five words long | 13,616 |
| Not written by a project insider | 12,981 |
| Not a repeat of a known problem | **9,455** |

About one in ten of these was fixed within a year.

## How I tested it

**The five details** are steps to follow, when it started, a link to where it happens, the exact error, and a picture. Most come from [What Makes a Good Bug Report?](https://doi.org/10.1145/1453101.1453146), a survey of developers and users of Apache, Eclipse and Mozilla. I added when it started, because it's what a help desk asks. That study mostly asked people what they find helpful. This one looks at what happened to the reports.

**Finding them** takes eleven short text rules in [`src/rules.json`](src/rules.json), covering the five details and six other habits, such as being polite or sounding upset. The web page uses the same file.

**Comparing like with like** uses logistic regression. It holds the product, operating system, year, length and topic the same, so a clear report about PDFs is compared with an unclear one about PDFs. Intervals come from resampling the reports 1,000 times.

**Testing on the future.** Each prediction model learns only from reports whose year was over, then ranks reports from later years.

![How well each model ranks reports it has never seen](figures/forecasts.png)

| What the model could see | 2022 | 2023 to March 2024 |
| --- | ---: | ---: |
| Length | 0.50 | 0.49 |
| Length, the five details and six other habits (logistic regression) | 0.53 | 0.55 |
| The same (random forest) | 0.56 | 0.54 |
| Every word (logistic regression on TF-IDF), without the rows above | **0.71** | **0.67** |

Every model also knows the product and operating system, which on their own score 0.48 in both periods. Scores are ROC AUC, where 0.5 is a coin flip and 1 is perfect. The random forest did no better than the simple model, so I kept the simple one.

## Two ways this nearly fooled me

- **Insiders.** Some people who use the public form know the project well and quote its source code. 22% of their reports get fixed, against 7% for everyone else, and they often keep it brief. Left in, they make "keep it short" look like good advice. I set them aside.
- **Words doing two jobs.** The topic was first measured from the same words as the details. A phrase like "after the update" counted as both, which made saying when a problem started look worth 4.6 points instead of 2.7. The topic is now measured with those phrases taken out.

## Does the answer survive other choices?

How much higher the odds of a fix are for each additional detail:

| | |
| --- | ---: |
| Main result | +23% |
| Firefox only | +25% |
| Thunderbird only | +20% |
| 2020 and 2021 | +25% |
| 2022 to 2024 | +23% |
| Counting repeats of known problems as not fixed | +22% |
| Without holding the topic the same | +34% |

I also looked at all eleven habits one at a time. After allowing for eleven chances to be lucky, two stand out: numbered steps go with more fixes, and saying it "always" happens goes with fewer. Politeness and frustration made no clear difference. Treat these as hints. The full table is in [`reports/checklist.csv`](reports/checklist.csv).

## What it can't say

- This shows that details and fixes go together. It can't prove one causes the other, because people who give clear steps may also find clearer bugs.
- The rules read words and not meaning. A report that says "screenshot attached" may have nothing attached.
- "Fixed" means Mozilla marked it so within a year. A report can also help without that.
- Reports with three or more details are few (228), so that rate is uncertain.
- These are two Mozilla products. Other projects, and IT desks, may differ.

## Run it

Use Python 3.12 or newer. It takes about 10 minutes, nearly all of it resampling.

```sh
pip install -r requirements.txt
python -m pytest -q
git clone https://github.com/av9ash/gitbugs data/gitbugs
git -C data/gitbugs checkout eadf2d6794990a1aaa26d0ae15391f29f8969301
python scripts/analyze.py data/gitbugs
python scripts/figures.py
```

`src/reports.py` reads and filters the reports, `src/model.py` holds the estimates and models, and `reports/` has every number used above.

## Credits

By [Abdallah Gazal](https://amgazal.com), with help from Claude, an AI assistant.

Data from *GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More* by Avinash Patil ([arXiv 2504.09651](https://arxiv.org/abs/2504.09651)), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I filtered it and added the outcomes and features described above. The reports themselves aren't copied here.
