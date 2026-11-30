-- Overall treatment effect
SELECT
    treatment,
    COUNT(*) AS customers,
    AVG(conversion) AS conversion_rate,
    AVG(visit) AS visit_rate
FROM uplift.raw_customers
GROUP BY treatment
ORDER BY treatment;

-- Covariate balance: standardized mean difference approximation
SELECT
    'feature_1' AS feature,
    AVG(CASE WHEN treatment = 1 THEN feature_1 END) AS treated_mean,
    AVG(CASE WHEN treatment = 0 THEN feature_1 END) AS control_mean
FROM uplift.raw_customers;

-- Top customers by predicted uplift
SELECT
    customer_id,
    predicted_uplift,
    recommended_action
FROM uplift.predictions
WHERE run_id = 'your_run_id'
ORDER BY predicted_uplift DESC
LIMIT 100;

-- Policy comparison
SELECT
    policy_name,
    budget,
    customers_targeted,
    expected_incremental_conversions,
    expected_incremental_profit
FROM uplift.policy_results
ORDER BY expected_incremental_profit DESC;