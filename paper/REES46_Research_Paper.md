# REES46 E-Commerce Clickstream Data Mining Study

**Methodology candidate — actual-data results pending**

## Objective

Study recorded commerce events using transparent course-level data mining methods. The source consists of two monthly CSV files (October–November 2019). Events, sessions, users and time periods are distinct units of analysis.

## Methods

1. Inspect the schema, nominal identifiers, event frequencies, price statistics, distributions, and daily activity.
2. Audit null or invalid timestamps, types, identifiers and prices. Retain valid behavioral events irrespective of price availability; avoid unjustified duplicate and outlier deletion. Use an event sample for exploratory operations only.
3. Forecast next-hour purchase event counts using multiple linear regression and lag-only predictors. Compare October training versus chronological November testing against the prior hour and the same hour yesterday.
4. Classify purchase recording in the next complete week for active users in a fixed user sample, using earlier-week event counts and active days. Fit a decision tree, choose its depth and decision threshold using October validation labels, then evaluate on the designated November observation/target weeks. Report AP, ROC-AUC, F1, precision, recall and accuracy with majority and all-positive baselines.
5. Use two-level Apriori for one-category-to-one-category rules, including all eligible purchase sessions in the item support denominator. Report support, absolute support count, confidence and lift.
6. Use K-means on log-transformed and scaled buyer features, comparing candidate cluster numbers on a sample and fitting the selected model on the entire buyer table. Report profiles and exploratory separation.
7. Rank unusual daily changes using distance to the fourth nearest other day, without assuming a multivariate Gaussian distribution or claiming a detected outage.

## Results and conclusion

Populate only after the final Notebook executes on both original CSV files. Report data quality findings, baseline comparisons, the test metrics, association coverage and rules, cluster profiles, and observed anomaly rankings directly from the saved run. A weak or negative model result is a valid finding. The synthetic software checks are not empirical results.

## Limitations

Recorded purchase events are not invoices or confirmed revenue. The period covers only two months. An event absent from the source is not necessarily absent from the real world. Results on sampled active users and known-category purchase sessions have specific populations. Clustering and anomaly detection are exploratory, not causal or diagnostic.

## References

- Course [practical notebooks](https://github.com/GhamdanDev/data-mining/tree/main/tutorials), 1–6, 8 and 9.
- Tan, Steinbach, Karpatne & Kumar. *Introduction to Data Mining*, 2nd ed., Pearson, 2019, chapters 1–5 and 9.
- Han, Pei & Tong. *Data Mining: Concepts and Techniques*, 4th ed., Morgan Kaufmann, chapters 2, 4, 6, 8 and 11.
- Kechinov. [E-commerce behavior data from multi-category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store), REES46, 2019.
