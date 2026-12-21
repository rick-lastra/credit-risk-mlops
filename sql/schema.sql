-- ============================================================================
-- Schema relacional - Home Credit Default Risk (credit-risk-mlops / Fase 2)
-- ============================================================================
-- Tablas:
--   1. application_train     (PK: sk_id_curr, target: SMALLINT NOT NULL)
--   2. bureau                (PK: sk_id_bureau, FK: sk_id_curr -> application_train)
--   3. previous_application  (PK: sk_id_prev, FK: sk_id_curr -> application_train)
--   4. installments_payments (índices en sk_id_curr y sk_id_prev)
--
-- Nota: Todos los nombres de columna están en minúsculas (snake_case) para
-- coincidir con los CSVs normalizados en la carga y evitar comillas en SQL.
-- ============================================================================

-- 1. application_train (122 columnas)
CREATE TABLE IF NOT EXISTS application_train (
    sk_id_curr                  BIGINT PRIMARY KEY,
    target                      SMALLINT NOT NULL CHECK (target IN (0, 1)),
    name_contract_type          TEXT,
    code_gender                 TEXT,
    flag_own_car                TEXT,
    flag_own_realty             TEXT,
    cnt_children                INTEGER,
    amt_income_total            DOUBLE PRECISION,
    amt_credit                  DOUBLE PRECISION,
    amt_annuity                 DOUBLE PRECISION,
    amt_goods_price             DOUBLE PRECISION,
    name_type_suite             TEXT,
    name_income_type            TEXT,
    name_education_type         TEXT,
    name_family_status          TEXT,
    name_housing_type           TEXT,
    region_population_relative  DOUBLE PRECISION,
    days_birth                  INTEGER,
    days_employed               INTEGER,
    days_registration           DOUBLE PRECISION,
    days_id_publish             INTEGER,
    own_car_age                 DOUBLE PRECISION,
    flag_mobil                  SMALLINT,
    flag_emp_phone              SMALLINT,
    flag_work_phone             SMALLINT,
    flag_cont_mobile            SMALLINT,
    flag_phone                  SMALLINT,
    flag_email                  SMALLINT,
    occupation_type             TEXT,
    cnt_fam_members             DOUBLE PRECISION,
    region_rating_client        SMALLINT,
    region_rating_client_w_city SMALLINT,
    weekday_appr_process_start  TEXT,
    hour_appr_process_start     SMALLINT,
    reg_region_not_live_region  SMALLINT,
    reg_region_not_work_region  SMALLINT,
    live_region_not_work_region SMALLINT,
    reg_city_not_live_city      SMALLINT,
    reg_city_not_work_city      SMALLINT,
    live_city_not_work_city     SMALLINT,
    organization_type           TEXT,
    ext_source_1                DOUBLE PRECISION,
    ext_source_2                DOUBLE PRECISION,
    ext_source_3                DOUBLE PRECISION,
    apartments_avg              DOUBLE PRECISION,
    basementarea_avg            DOUBLE PRECISION,
    years_beginexpluatation_avg DOUBLE PRECISION,
    years_build_avg             DOUBLE PRECISION,
    commonarea_avg              DOUBLE PRECISION,
    elevators_avg               DOUBLE PRECISION,
    entrances_avg               DOUBLE PRECISION,
    floorsmax_avg               DOUBLE PRECISION,
    floorsmin_avg               DOUBLE PRECISION,
    landarea_avg                DOUBLE PRECISION,
    livingapartments_avg        DOUBLE PRECISION,
    livingarea_avg              DOUBLE PRECISION,
    nonlivingapartments_avg     DOUBLE PRECISION,
    nonlivingarea_avg           DOUBLE PRECISION,
    apartments_mode             DOUBLE PRECISION,
    basementarea_mode           DOUBLE PRECISION,
    years_beginexpluatation_mode DOUBLE PRECISION,
    years_build_mode            DOUBLE PRECISION,
    commonarea_mode             DOUBLE PRECISION,
    elevators_mode              DOUBLE PRECISION,
    entrances_mode              DOUBLE PRECISION,
    floorsmax_mode              DOUBLE PRECISION,
    floorsmin_mode              DOUBLE PRECISION,
    landarea_mode               DOUBLE PRECISION,
    livingapartments_mode       DOUBLE PRECISION,
    livingarea_mode             DOUBLE PRECISION,
    nonlivingapartments_mode    DOUBLE PRECISION,
    nonlivingarea_mode          DOUBLE PRECISION,
    apartments_medi             DOUBLE PRECISION,
    basementarea_medi           DOUBLE PRECISION,
    years_beginexpluatation_medi DOUBLE PRECISION,
    years_build_medi            DOUBLE PRECISION,
    commonarea_medi             DOUBLE PRECISION,
    elevators_medi              DOUBLE PRECISION,
    entrances_medi              DOUBLE PRECISION,
    floorsmax_medi              DOUBLE PRECISION,
    floorsmin_medi              DOUBLE PRECISION,
    landarea_medi               DOUBLE PRECISION,
    livingapartments_medi       DOUBLE PRECISION,
    livingarea_medi             DOUBLE PRECISION,
    nonlivingapartments_medi    DOUBLE PRECISION,
    nonlivingarea_medi          DOUBLE PRECISION,
    fondkapremont_mode          TEXT,
    housetype_mode              TEXT,
    totalarea_mode              DOUBLE PRECISION,
    wallsmaterial_mode          TEXT,
    emergencystate_mode         TEXT,
    obs_30_cnt_social_circle    DOUBLE PRECISION,
    def_30_cnt_social_circle    DOUBLE PRECISION,
    obs_60_cnt_social_circle    DOUBLE PRECISION,
    def_60_cnt_social_circle    DOUBLE PRECISION,
    days_last_phone_change      DOUBLE PRECISION,
    flag_document_2             SMALLINT,
    flag_document_3             SMALLINT,
    flag_document_4             SMALLINT,
    flag_document_5             SMALLINT,
    flag_document_6             SMALLINT,
    flag_document_7             SMALLINT,
    flag_document_8             SMALLINT,
    flag_document_9             SMALLINT,
    flag_document_10            SMALLINT,
    flag_document_11            SMALLINT,
    flag_document_12            SMALLINT,
    flag_document_13            SMALLINT,
    flag_document_14            SMALLINT,
    flag_document_15            SMALLINT,
    flag_document_16            SMALLINT,
    flag_document_17            SMALLINT,
    flag_document_18            SMALLINT,
    flag_document_19            SMALLINT,
    flag_document_20            SMALLINT,
    flag_document_21            SMALLINT,
    amt_req_credit_bureau_hour  DOUBLE PRECISION,
    amt_req_credit_bureau_day   DOUBLE PRECISION,
    amt_req_credit_bureau_week  DOUBLE PRECISION,
    amt_req_credit_bureau_mon   DOUBLE PRECISION,
    amt_req_credit_bureau_qrt   DOUBLE PRECISION,
    amt_req_credit_bureau_year  DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_application_train_target
    ON application_train (target);


-- 2. bureau (17 columnas)
CREATE TABLE IF NOT EXISTS bureau (
    sk_id_curr              BIGINT NOT NULL,
    sk_id_bureau            BIGINT PRIMARY KEY,
    credit_active           TEXT,
    credit_currency         TEXT,
    days_credit             INTEGER,
    credit_day_overdue      INTEGER,
    days_credit_enddate     DOUBLE PRECISION,
    days_enddate_fact       DOUBLE PRECISION,
    amt_credit_max_overdue  DOUBLE PRECISION,
    cnt_credit_prolong      INTEGER,
    amt_credit_sum          DOUBLE PRECISION,
    amt_credit_sum_debt     DOUBLE PRECISION,
    amt_credit_sum_limit    DOUBLE PRECISION,
    amt_credit_sum_overdue  DOUBLE PRECISION,
    credit_type             TEXT,
    days_credit_update      INTEGER,
    amt_annuity             DOUBLE PRECISION,
    CONSTRAINT fk_bureau_sk_id_curr
        FOREIGN KEY (sk_id_curr)
        REFERENCES application_train (sk_id_curr)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_bureau_sk_id_curr
    ON bureau (sk_id_curr);


-- 3. previous_application (37 columnas)
CREATE TABLE IF NOT EXISTS previous_application (
    sk_id_prev                  BIGINT PRIMARY KEY,
    sk_id_curr                  BIGINT NOT NULL,
    name_contract_type          TEXT,
    amt_annuity                 DOUBLE PRECISION,
    amt_application             DOUBLE PRECISION,
    amt_credit                  DOUBLE PRECISION,
    amt_down_payment            DOUBLE PRECISION,
    amt_goods_price             DOUBLE PRECISION,
    weekday_appr_process_start  TEXT,
    hour_appr_process_start     SMALLINT,
    flag_last_appl_per_contract TEXT,
    nflag_last_appl_in_day      SMALLINT,
    rate_down_payment           DOUBLE PRECISION,
    rate_interest_primary       DOUBLE PRECISION,
    rate_interest_privileged    DOUBLE PRECISION,
    name_cash_loan_purpose      TEXT,
    name_contract_status        TEXT,
    days_decision               INTEGER,
    name_payment_type           TEXT,
    code_reject_reason          TEXT,
    name_type_suite             TEXT,
    name_client_type            TEXT,
    name_goods_category         TEXT,
    name_portfolio              TEXT,
    name_product_type           TEXT,
    channel_type                TEXT,
    sellerplace_area            INTEGER,
    name_seller_industry        TEXT,
    cnt_payment                 DOUBLE PRECISION,
    name_yield_group            TEXT,
    product_combination         TEXT,
    days_first_drawing          DOUBLE PRECISION,
    days_first_due              DOUBLE PRECISION,
    days_last_due_1st_version   DOUBLE PRECISION,
    days_last_due               DOUBLE PRECISION,
    days_termination            DOUBLE PRECISION,
    nflag_insured_on_approval   DOUBLE PRECISION,
    CONSTRAINT fk_previous_application_sk_id_curr
        FOREIGN KEY (sk_id_curr)
        REFERENCES application_train (sk_id_curr)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_previous_application_sk_id_curr
    ON previous_application (sk_id_curr);


-- 4. installments_payments (8 columnas)
CREATE TABLE IF NOT EXISTS installments_payments (
    sk_id_prev              BIGINT NOT NULL,
    sk_id_curr              BIGINT NOT NULL,
    num_instalment_version  DOUBLE PRECISION,
    num_instalment_number   INTEGER,
    days_instalment         DOUBLE PRECISION,
    days_entry_payment      DOUBLE PRECISION,
    amt_instalment          DOUBLE PRECISION,
    amt_payment             DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_installments_payments_sk_id_curr
    ON installments_payments (sk_id_curr);

CREATE INDEX IF NOT EXISTS idx_installments_payments_sk_id_prev
    ON installments_payments (sk_id_prev);
