# Bank Marketing Effectiveness

Which customers should a bank contact, which ads reach the most people, and what can the data
actually prove? This project answers those questions with two real datasets, a tested pipeline and
a dashboard.

![Dashboard](docs/dashboard.png)

## Main findings

| Question | Answer |
| --- | --- |
| Whom should the bank call first? | Customers who bought in an earlier campaign. Calling the top 20% this way found **1.48 times** the sales of calling at random in 2010. |
| Does machine learning help? | **No.** The trained model found 1.49 times, which is no real difference, and ranked customers slightly worse overall. |
| Do older or younger customers buy more? | Much less than it seems. Customers aged 60 or over look 5.6 times as likely to buy, but only 1.3 times among people called in the same month. |
| Which bank's Telegram ads are seen most? | No detectable difference. Neither the bank, the hour nor the weekend goes with more views across 130 ads. |
| Did Telegram ads bring in customers? | **Nobody can tell from this data.** The 2024 install and subscriber histories were not real histories ([audit](reports/audit_2024.md)). |

## The business problem

A bank's marketing team has limited money and calling time. It needs to know whom to contact and
which ads to pay for.

- **Users:** campaign managers, call centre leads and marketing analysts
- **Success measures:** sales found per call, ad views, and the extra sales marketing causes
- **Success criterion:** a ranking must beat a simple rule on later, unseen months

The project began in 2024 as an attempt to measure Bank of Abyssinia's ads on Tikvah, a large
Ethiopian Telegram channel. That data has no customers in it, so a public phone campaign dataset
was added to answer the customer questions. **The two datasets come from different banks, countries
and years, and are never combined.**

## How it works

```mermaid
flowchart LR
    A[UCI phone campaigns] --> C[Checksum and data checks]
    B[2024 Telegram ads and app reviews] --> C
    C --> D[Same-month group comparison]
    C --> E[Model chosen on 2009, tested on 2010]
    C --> F[(SQLite or PostgreSQL)]
    F --> G[Ad reach and ad-day comparison]
    H[Daily installs and subscribers] --> F
    D & E & G --> I[Reports and dashboard]
    J[Test planner] --> I
```

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Make. The first run downloads about 5 MB.

```bash
make setup       # install the locked dependencies
make pipeline    # download, check, analyse and write reports/ (about 1 minute)
make test        # run the tests
make dashboard   # open http://localhost:8501
```

With Docker:

```bash
docker compose up --build               # dashboard
docker compose run --rm pipeline        # rebuild the results, storing ads in PostgreSQL
```

Put your own customers in calling order. The file needs a `poutcome` column holding `success`,
`failure` or `nonexistent`:

```bash
uv run bankmkt rank customers.csv calling_order.csv
```

Size a marketing test with a control group:

```console
$ uv run bankmkt plan-test --baseline 0.05 --uplift 0.01
Contact 8,158 randomly chosen customers and leave 8,158 others alone to detect a rise from 5.0% to 6.0% 80% of the time.
```

Record today's totals, then compare days with and without ads once there are two weeks of them:

```bash
uv run bankmkt record app_installs 397581
uv run bankmkt ad-effect app_installs
```

## Phone campaigns

41,188 customers called by a Portuguese bank from May 2008 to November 2010. 4,640 of them opened a
term deposit.

### Comparing groups fairly

The subscription rate rose from 3% to over 50% while the bank called far fewer people. Any group
called mostly in the later months therefore looks like a good group.

![Monthly results](reports/phone/figures/monthly_results.png)

Comparing customers called **in the same month** removes this. The most striking case is customers
who refused an earlier offer. Pooled together they look 1.4 times as likely to buy. Within a month
they are about half as likely.

![Customer groups](reports/phone/figures/customer_groups.png)

Groups were tested on 2008 and 2009, corrected for testing 14 of them, then checked again on 2010.
Five differences held: earlier buyers, earlier refusers, mobile calls, Monday calls and age 60 or
over. The students, under-25s and graduates did not.

### Testing the model honestly

Public solutions for this dataset often report an AUC near 0.95. Two shortcuts explain it:

![Evaluation pitfalls](reports/phone/figures/evaluation_pitfalls.png)

- **Call length** is only known once the call is over, so it cannot help decide whom to call.
- **Random splits** let the model learn from months it is then tested on.

This project never uses call length or the number of calls as an input. It chose between 16 models
using 2009, trained only on earlier months, and tested the winner once on 2010. The score used is
the chance that a buyer outranks a non-buyer **called in the same month**, because that is the
choice a manager makes.

![Model against rule](reports/phone/figures/model_against_rule.png)

| 2010 test, 2,058 customers | Simple rule | Trained model |
| --- | --- | --- |
| Same-month AUC (95% range) | **0.68** (0.66 to 0.70) | 0.65 (0.62 to 0.67) |
| Sales from the top 20%, against random | 1.48x (1.42 to 1.55) | 1.49x (1.43 to 1.58) |

Shuffling each input shows why: almost all of the model's skill comes from the earlier campaign
result, which the rule already uses. The model also predicted a 32% subscription rate when the true
rate was 52%, so its scores are an order, not probabilities.

## Telegram ads

130 ads by six Ethiopian banks on the Tikvah channel, from May 2022 to May 2024.

![Ad views](reports/telegram/figures/ad_views.png)

- **Bank, hour and weekend make no detectable difference.** The median ad had 266,000 views.
- **One promising result did not survive.** Ads with several pictures had 13% more views. Leaving
  out March 2024 alone removes the difference completely.
- **Ads cannot be linked to app reviews.** Only three ads fall inside the three weeks of reviews.
- **Half of the 199 app reviews gave one star.** The word-based sentiment labels in the file agree
  with the stars less than half the time, and mark all five Amharic reviews as neutral. Use stars.

### Repairs to the raw files

| Problem | Repair | How it was checked |
| --- | --- | --- |
| Post numbers had 2^32 added | Subtracted | All 130 numbers and dates run in the same order |
| Some times were Ethiopian, others UTC | Converted to one clock | Post 87134 matches the 2024 notebook to the minute |
| The last three digits of some view counts were random | Cut to whole thousands | The same post matches to the nearest thousand |
| Some counts lost their "K", so 282 meant 282,000 | Multiplied by 1,000 | Falls in the range of the bank's other ads |
| An ad with four pictures counted as four ads | Counted once | 135 dated rows become 109 ads |

## Recommendations

1. Call earlier buyers first and earlier refusers last. Skip the model until it beats that rule.
2. Do not choose customers by age or job alone.
3. Do not pay more for a particular posting hour.
4. Record app installs and channel subscribers every day, starting now.
5. Leave a random group of customers uncontacted in the next campaign. It is the only way to learn
   how many sales marketing causes.

## Data

| Source | Use | Terms |
| --- | --- | --- |
| [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), from S. Moro, P. Cortez and P. Rita, *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems, 2014 | Phone campaigns | CC BY 4.0 |
| Telegram ads and app reviews collected in 2024 by [juniorworku](https://github.com/juniorworku) for the same training project | Ad reach | No licence stated, so the files are downloaded and never republished |

Every download is pinned by checksum. Raw files stay out of Git. The app review file contains
people's names, which the code never reads.

## Design choices

| Choice | Reason |
| --- | --- |
| Mantel-Haenszel odds ratios | Compare groups within a month, and are easy to check by hand |
| scikit-learn, 16 candidates | Enough to show the simple rule is hard to beat |
| Monthly refitting on past data only | Matches how a campaign would use the model |
| SQLite by default, PostgreSQL optional | Runs with no setup, and the same code works on a server |
| No API | Calling lists are made in batches, so a command and a CSV file fit better |

```text
src/bankmkt/
├── audit_2024.py     checks the results saved in the 2024 notebooks
├── experiment.py     test size, break-even and uplift
├── phone/            data checks, group comparison, model, charts
├── telegram/         repairs, database, reach, ad-day comparison, charts
├── dashboard.py      Streamlit app
└── cli.py            commands
notebooks/archive/    the original 2024 notebooks
reports/              published results and charts
tests/
```

## Tests

`make test` covers the data repairs, the statistics (planted effects must be found, and absent ones
must not), leaks from future months, the database, the dashboard and the full pipeline. GitHub
Actions runs the same checks on every pull request, with PostgreSQL and the Docker image.

PostgreSQL tests are skipped locally unless `TEST_POSTGRES_URL` is set.

## Limitations

- **Everyone in the phone data was called**, so it shows who buys, not who buys because of a call.
- The phone data is from Portugal during a financial crisis. Test the calling rule on Ethiopian
  customers before relying on it.
- The bank changed whom it called over time. Same-month comparison reduces that problem but cannot
  remove it.
- Groups were first compared as 2008 against later years. 2008 had too few earlier buyers to test,
  so the split was changed to match the model's.
- Views are not customers, and the same person can be counted for many ads.
- Posts were found by bank hashtags, so a few may be bank news instead of paid ads.
