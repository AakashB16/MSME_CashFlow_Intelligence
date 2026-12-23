"""Checks on data integrity, formulas, leakage and claims. Expected values come from publishers or are worked by hand."""
import sys, sqlite3; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/"src"), str(ROOT/"experiments")]
import numpy as np, pandas as pd, pytest
from config import *; import ml_models as ml; from analyse_experiment import analyse, anova_icc; from experiment import n_per_arm

def test_raw_files_unchanged():
    m = pd.read_csv(DOCS/"raw_file_manifest.csv"); assert all(sha256(ROOT/f) == h for f, h in zip(m.file, m.sha256))
def test_publisher_checks():
    c = load_json("source_checks.json"); assert [x["check"] for x in c if not x["passed"]] == ["firms"]   # documented difference
def test_ratio_never_invents_values():
    assert np.isnan(ratio([1,1,0],[0,-2,0])).all() and ratio([3],[2])[0] == 1.5
def test_ratios_by_hand():   # firm C_1, 1999, from the raw file: CA 511.267, CL 163.816, inventory 336.018, TA 740.998, TL 401.483, EBIT 70.658, sales 1024.333
    r = pd.read_parquet(PROC/"us_features.parquet").query("firm_id=='C_1' and year==1999").iloc[0]
    assert r.current_ratio == pytest.approx(511.267/163.816) and r.quick_ratio == pytest.approx((511.267-336.018)/163.816)
    assert r.debt_to_equity == pytest.approx(401.483/(740.998-401.483)) and r.operating_margin == pytest.approx(70.658/1024.333)
    assert r.altman_z == pytest.approx(1.2*(511.267-163.816)/740.998+1.4*201.026/740.998+3.3*70.658/740.998+.6*372.7519/401.483+1024.333/740.998)
def test_label_marks_one_year_per_failed_firm():
    d = pd.read_parquet(PROC/"us_features.parquet"); g = d.groupby("firm_id"); assert g.bankrupt_next_year.sum().max() == 1 and d.bankrupt_next_year.sum() == d[d.eventual_status=="failed"].firm_id.nunique()
def test_growth_uses_only_the_previous_year():
    d = pd.read_parquet(PROC/"us_features.parquet").sort_values(["firm_id","year"]); gap = d.year.values[1:] != d.year.values[:-1]+1; new = d.firm_id.values[1:] != d.firm_id.values[:-1]; assert d.revenue_growth.values[1:][gap|new].size and np.isnan(d.revenue_growth.values[1:][gap|new]).all()
def test_no_leaking_fields_in_models():
    assert not set(ml.SBA_NUM+ml.SBA_CAT) & {"term_months","charged_off_amount","status","gross_disbursed","approval_fy"}; assert not set(ml.US_NUM) & {"roa_next","current_ratio_next","eventual_status","year","firm_id"}
    M = load_json("ml_results.json"); assert "X27" in M["polish"]["excluded_variables"] and "X24" not in ml.PL_X
def test_database_matches_files():
    c = sqlite3.connect(DB); n = lambda q: c.execute(q).fetchone()[0]; assert n("select count(*) from loan") == 899164 and n("select count(*) from financial_statement") == 78682 and n("select sum(outcome) from financial_distress_indicator where source_id='us_public'") == 609
def test_published_trial_result_reproduced():
    e = load_json("experiment_results.json")["published_check"]; assert e["profit_non_imputed"]["n"] == 6239 and round(e["profit_non_imputed"]["control_mean"]) == 745 and e["expenditures_non_imputed"]["n"] == 6685 and round(e["expenditures_non_imputed"]["control_mean"]) == 4055
def test_sample_size_formula():   # Lachin/Fleiss unpooled, p0=.5 p1=.4, alpha .05, power .8 -> 385 per arm
    assert n_per_arm(.5, .2, .05, .8, attrition=0) == pytest.approx(385, abs=1)
def test_template_refuses_missing_columns():
    with pytest.raises(SystemExit): analyse(pd.DataFrame({"unit_id":[1],"arm":["A"]}), "A", ["shortage"])
def test_alerts_trial_has_no_results():
    k = pd.read_csv(RESULTS/"kpi_framework.csv"); assert k[k.evidence=="Needs the proposed trial"].value.isna().all() and len(k[k.evidence=="Needs the proposed trial"]) == 10
def test_models_reload_and_score():
    import joblib; m = joblib.load(MODELS/"us_bankruptcy_next_year_best.joblib"); d = pd.read_parquet(PROC/"us_features.parquet").tail(5); p = m.predict_proba(d[ml.US_NUM])[:,1]; assert ((p>=0)&(p<=1)).all()
