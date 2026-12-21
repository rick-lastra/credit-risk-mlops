-- ============================================================================
-- Query analítica de features - Home Credit Default Risk (Fase 2)
-- ============================================================================
-- Construye una tabla ancha a nivel cliente (1 fila = 1 sk_id_curr) usando:
--   1. CTEs de agregación: bureau_agg, prev_app_agg, installments_agg
--   2. Window functions:
--        - prev_app_latest: última solicitud previa por cliente (ROW_NUMBER)
--        - bureau_latest: crédito en buró más reciente por cliente (ROW_NUMBER)
--   3. LEFT JOIN final contra application_train (conserva las 50,000 filas)
-- ============================================================================

WITH bureau_ranked AS (
    SELECT
        sk_id_curr,
        sk_id_bureau,
        credit_active,
        days_credit,
        credit_day_overdue,
        amt_credit_sum,
        amt_credit_sum_debt,
        amt_credit_sum_limit,
        amt_credit_sum_overdue,
        ROW_NUMBER() OVER (
            PARTITION BY sk_id_curr
            ORDER BY days_credit DESC, sk_id_bureau DESC
        ) AS rn_latest
    FROM bureau
),

bureau_agg AS (
    SELECT
        sk_id_curr,
        COUNT(*) AS bureau_total_credits,
        COUNT(*) FILTER (WHERE credit_active = 'Active') AS bureau_active_credits,
        COUNT(*) FILTER (WHERE credit_active = 'Closed') AS bureau_closed_credits,
        COALESCE(SUM(amt_credit_sum_debt), 0) AS bureau_total_debt,
        COALESCE(SUM(amt_credit_sum_limit), 0) AS bureau_total_limit,
        COALESCE(SUM(amt_credit_sum_overdue), 0) AS bureau_total_overdue,
        SUM(amt_credit_sum_debt) / NULLIF(SUM(amt_credit_sum_limit), 0) AS bureau_debt_limit_ratio,
        AVG(credit_day_overdue) AS bureau_avg_overdue_days,
        MAX(credit_day_overdue) AS bureau_max_overdue_days,
        MAX(days_credit) AS bureau_most_recent_credit_days,
        MIN(days_credit) AS bureau_oldest_credit_days
    FROM bureau_ranked
    GROUP BY sk_id_curr
),

bureau_latest AS (
    SELECT
        sk_id_curr,
        credit_active AS bureau_latest_status,
        days_credit AS bureau_latest_days_credit,
        amt_credit_sum_debt AS bureau_latest_debt
    FROM bureau_ranked
    WHERE rn_latest = 1
),

prev_app_ranked AS (
    SELECT
        sk_id_curr,
        sk_id_prev,
        name_contract_type,
        name_contract_status,
        amt_application,
        amt_credit,
        days_decision,
        code_reject_reason,
        ROW_NUMBER() OVER (
            PARTITION BY sk_id_curr
            ORDER BY days_decision DESC, sk_id_prev DESC
        ) AS rn_latest
    FROM previous_application
),

prev_app_agg AS (
    SELECT
        sk_id_curr,
        COUNT(*) AS prev_total_apps,
        COUNT(*) FILTER (WHERE name_contract_status = 'Approved') AS prev_approved_apps,
        COUNT(*) FILTER (WHERE name_contract_status = 'Refused') AS prev_refused_apps,
        COUNT(*) FILTER (WHERE name_contract_status = 'Canceled') AS prev_canceled_apps,
        COUNT(*) FILTER (WHERE name_contract_status = 'Approved')::DOUBLE PRECISION
            / NULLIF(COUNT(*), 0) AS prev_approval_rate,
        COUNT(*) FILTER (WHERE name_contract_status = 'Refused')::DOUBLE PRECISION
            / NULLIF(COUNT(*), 0) AS prev_refusal_rate,
        AVG(amt_application) AS prev_avg_amt_application,
        AVG(amt_credit) AS prev_avg_amt_credit,
        AVG(amt_credit / NULLIF(amt_application, 0)) AS prev_avg_credit_to_app_ratio,
        MAX(days_decision) AS prev_most_recent_decision_days
    FROM prev_app_ranked
    GROUP BY sk_id_curr
),

prev_app_latest AS (
    SELECT
        sk_id_curr,
        name_contract_status AS prev_latest_status,
        name_contract_type AS prev_latest_contract_type,
        amt_application AS prev_latest_amt_application,
        amt_credit AS prev_latest_amt_credit,
        days_decision AS prev_latest_days_decision,
        code_reject_reason AS prev_latest_reject_reason
    FROM prev_app_ranked
    WHERE rn_latest = 1
),

installments_enriched AS (
    SELECT
        sk_id_curr,
        amt_instalment,
        amt_payment,
        (days_entry_payment - days_instalment) AS payment_delay_days,
        (amt_payment - amt_instalment) AS payment_diff_amt,
        amt_payment / NULLIF(amt_instalment, 0) AS payment_to_instalment_ratio
    FROM installments_payments
),

installments_agg AS (
    SELECT
        sk_id_curr,
        COUNT(*) AS inst_total_payments,
        COALESCE(SUM(amt_payment), 0) AS inst_total_paid,
        COALESCE(SUM(amt_instalment), 0) AS inst_total_due,
        SUM(amt_payment) / NULLIF(SUM(amt_instalment), 0) AS inst_paid_to_due_ratio,
        AVG(payment_delay_days) AS inst_avg_delay_days,
        MAX(payment_delay_days) AS inst_max_delay_days,
        MIN(payment_delay_days) AS inst_min_delay_days,
        AVG(CASE WHEN payment_delay_days > 0 THEN 1.0 ELSE 0.0 END) AS inst_late_payment_rate,
        COALESCE(SUM(payment_diff_amt), 0) AS inst_total_payment_diff
    FROM installments_enriched
    GROUP BY sk_id_curr
)

SELECT
    -- Identificador y target
    a.sk_id_curr,
    a.target,

    -- Variables base de application_train
    a.name_contract_type,
    a.code_gender,
    a.flag_own_car,
    a.flag_own_realty,
    a.cnt_children,
    a.name_income_type,
    a.name_education_type,
    a.name_family_status,
    a.name_housing_type,
    a.amt_income_total,
    a.amt_credit,
    a.amt_annuity,
    a.amt_goods_price,
    ROUND((-a.days_birth / 365.25)::NUMERIC, 2)::DOUBLE PRECISION AS age_years,
    CASE
        WHEN a.days_employed = 365243 THEN NULL
        ELSE ROUND((-a.days_employed / 365.25)::NUMERIC, 2)::DOUBLE PRECISION
    END AS employed_years,
    a.ext_source_1,
    a.ext_source_2,
    a.ext_source_3,
    (
        COALESCE(a.ext_source_1, 0)
        + COALESCE(a.ext_source_2, 0)
        + COALESCE(a.ext_source_3, 0)
    ) / NULLIF(
        (CASE WHEN a.ext_source_1 IS NOT NULL THEN 1 ELSE 0 END)
        + (CASE WHEN a.ext_source_2 IS NOT NULL THEN 1 ELSE 0 END)
        + (CASE WHEN a.ext_source_3 IS NOT NULL THEN 1 ELSE 0 END),
        0
    ) AS ext_source_mean,
    a.amt_credit / NULLIF(a.amt_income_total, 0) AS credit_income_ratio,
    a.amt_annuity / NULLIF(a.amt_income_total, 0) AS annuity_income_ratio,
    a.amt_credit / NULLIF(a.amt_goods_price, 0) AS credit_goods_ratio,

    -- Indicadores de cobertura de historial
    CASE WHEN b.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END AS has_bureau_history,
    CASE WHEN p.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END AS has_prev_app_history,
    CASE WHEN i.sk_id_curr IS NOT NULL THEN 1 ELSE 0 END AS has_installments_history,

    -- Features de bureau (agregadas + último crédito vía window function)
    COALESCE(b.bureau_total_credits, 0) AS bureau_total_credits,
    COALESCE(b.bureau_active_credits, 0) AS bureau_active_credits,
    COALESCE(b.bureau_closed_credits, 0) AS bureau_closed_credits,
    COALESCE(b.bureau_total_debt, 0) AS bureau_total_debt,
    COALESCE(b.bureau_total_limit, 0) AS bureau_total_limit,
    COALESCE(b.bureau_total_overdue, 0) AS bureau_total_overdue,
    b.bureau_debt_limit_ratio,
    b.bureau_avg_overdue_days,
    b.bureau_max_overdue_days,
    b.bureau_most_recent_credit_days,
    b.bureau_oldest_credit_days,
    bl.bureau_latest_status,
    bl.bureau_latest_days_credit,
    bl.bureau_latest_debt,

    -- Features de previous_application (agregadas + última solicitud vía window function)
    COALESCE(p.prev_total_apps, 0) AS prev_total_apps,
    COALESCE(p.prev_approved_apps, 0) AS prev_approved_apps,
    COALESCE(p.prev_refused_apps, 0) AS prev_refused_apps,
    COALESCE(p.prev_canceled_apps, 0) AS prev_canceled_apps,
    p.prev_approval_rate,
    p.prev_refusal_rate,
    p.prev_avg_amt_application,
    p.prev_avg_amt_credit,
    p.prev_avg_credit_to_app_ratio,
    p.prev_most_recent_decision_days,
    pl.prev_latest_status,
    pl.prev_latest_contract_type,
    pl.prev_latest_amt_application,
    pl.prev_latest_amt_credit,
    pl.prev_latest_days_decision,
    pl.prev_latest_reject_reason,

    -- Features de installments_payments
    COALESCE(i.inst_total_payments, 0) AS inst_total_payments,
    COALESCE(i.inst_total_paid, 0) AS inst_total_paid,
    COALESCE(i.inst_total_due, 0) AS inst_total_due,
    i.inst_paid_to_due_ratio,
    i.inst_avg_delay_days,
    i.inst_max_delay_days,
    i.inst_min_delay_days,
    i.inst_late_payment_rate,
    COALESCE(i.inst_total_payment_diff, 0) AS inst_total_payment_diff

FROM application_train a
LEFT JOIN bureau_agg b
    ON b.sk_id_curr = a.sk_id_curr
LEFT JOIN bureau_latest bl
    ON bl.sk_id_curr = a.sk_id_curr
LEFT JOIN prev_app_agg p
    ON p.sk_id_curr = a.sk_id_curr
LEFT JOIN prev_app_latest pl
    ON pl.sk_id_curr = a.sk_id_curr
LEFT JOIN installments_agg i
    ON i.sk_id_curr = a.sk_id_curr;
