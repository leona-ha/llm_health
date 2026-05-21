#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create synthetic DigiHero and PSYMPACT datasets for the LLM health-seeking repository.

The generated files are intended for code review and demonstration only.
They are fully synthetic and must not be interpreted as study data.

Outputs, by default:
    data/demo/digihero_synthetic.csv                  # semicolon-separated
    data/demo/psympact_synthetic.csv                  # comma-separated


Usage:
    python scripts/make_synthetic_data.py
    python scripts/make_synthetic_data.py --n-digihero 3000 --n-psympact 1500 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


REFERENCE_YEAR = 2026


# ---------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def bernoulli(rng: np.random.Generator, p: np.ndarray | float) -> np.ndarray:
    p_arr = np.clip(np.asarray(p), 0.001, 0.999)
    return rng.binomial(1, p_arr)


def choice_from_rows(
    rng: np.random.Generator,
    values: list,
    probs: np.ndarray,
) -> np.ndarray:
    """Row-wise categorical draws from a common value list and row-specific probabilities."""
    out = []
    values_arr = np.array(values, dtype=object)
    for p in probs:
        p = np.asarray(p, dtype=float)
        p = p / p.sum()
        out.append(rng.choice(values_arr, p=p))
    return np.array(out, dtype=object)



# ---------------------------------------------------------------------
# DigiHero synthetic data
# ---------------------------------------------------------------------

DIGIHERO_SCHOOL_VALUES = [
    "Allgemeine oder fachgebundene Hochschulreife/Abitur (Gymnasium bzw. Abschluss der Erweiterten Oberschule (der DDR))",
    "Fachhochschulreife, Abschluss einer Fachoberschule",
    "Realschulabschluss (Mittlere Reife)",
    "Polytechnische Oberschule der DDR mit Abschluss der 10. Klasse",
    "Hauptschulabschluss (Volksschulabschluss)",
    "Polytechnische Oberschule der DDR mit Abschluss der 8. oder 9. Klasse",
    "von der Schule abgegangen ohne Hauptschulabschluss (Volksschulabschluss)",
    "Einen anderen Schulabschluss",
]

DIGIHERO_VOCATIONAL_VALUES = [
    "Betriebliche Berufsausbildung (Lehre) abgeschlossen",
    "Schulische Berufsausbildung abgeschlossen (Berufsfachschule, Handelsschule. Vorbereitungsdienst für den mittleren Dienst in der öffentlichen Verwaltung)",
    "Ausbildung an einer Fach-, Meister-, Technikerschule, Berufs- oder Fachakademie abgeschlossen",
    "Ausbildung an einer Fachschule der DDR abgeschlossen",
    "Bachelor an einer (Fach-) Hochschule abgeschlossen",
    "Fachhochschulabschluss (z.B. Diplom, Master)",
    "Universitätsabschluss (z.B. Diplom, Magister, Staatsexamen, Master)",
    "Promotion",
    "Keinen beruflichen Abschluss und nicht in beruflicher Ausbildung",
    "Noch in beruflicher Ausbildung (Berufsvorbereitungsjahr, Ausbildung, Praktikum, Studium)",
    "Einen anderen beruflichen Abschluss",
]

DIGIHERO_MEDICAL_PURPOSE_COLS = [
    "ki_wie_haeufig_nutzen_sie_ki_programme_fuer_die_folgend",
    "ki_wie_haeufig_nutzen_sie_ki_programme_fuer_die_folgend_2",
    "ki_wie_haeufig_nutzen_sie_ki_programme_fuer_die_folgend_3",
]

DIGIHERO_EMOTIONAL_PURPOSE_COLS = [
    "ki_bei_aengsten_und_sorgen",
    "ki_bei_selbstzweifeln_oder_niedergeschlagenheit",
    "ki_bei_einsamkeit_z_b_um_jemanden_zum_reden_zu_haben_we",
    "ki_bei_zwischenmenschlichen_konflikten",
    "ki_bei_unsicherheiten_bei_entscheidungen_um_meine_gedan",
    "ki_bei_trauer_oder_verlust",
    "ki_wenn_grosse_lebensveraenderungen_anstehen",
    "ki_wie_haeufig_nutzen_sie_ki_programme_fuer_die_folgend_4",
    "ki_wie_haeufig_nutzen_sie_ki_programme_fuer_die_folgend_5",
    "ki_fuer_sonstige_gesundheits_psychische_oder_emotionale",
]

DIGIHERO_REASON_COLS_GENERAL = [
    "ki_ich_sehe_keinen_konkreten_nutzen_fuer_meinen_alltag",
    "ki_ich_habe_sorge_vor_falschinformationen",
    "ki_ich_moechte_keine_sensiblen_daten_oder_privaten_deta",
    "ki_warum_nutzen_sie_keine_ki_programme",
    "ki_ich_weiss_nicht_wie_ich_ki_fuer_spezielle_fragen_sin",
    "ki_ich_lehne_den_einsatz_von_ki_aus_prinzipiellen_ethis",
    "ki_sonstiges",
]

DIGIHERO_REASON_COLS_HEALTH = [
    "ki_ich_sehe_keinen_konkreten_nutzen_fuer_meinen_alltag_2",
    "ki_ich_habe_sorge_vor_falschinformationen_2",
    "ki_weshalb_nutzen_sie_keine_ki_programme_fuer_gesundhei",
    "ki_weshalb_nutzen_sie_keine_ki_programme_fuer_gesundhei_2",
    "ki_weshalb_nutzen_sie_keine_ki_programme_fuer_gesundhei_3",
    "ki_weshalb_nutzen_sie_keine_ki_programme_fuer_gesundhei_4",
    "ki_sonstiges_2",
]

DIGIHERO_TOOL_COLS = [
    "ki_chatgpt_von_openai",
    "ki_gemini_von_google",
    "ki_claude_von_anthropic",
    "ki_grok_von_x",
    "ki_perplexity_ai",
    "ki_llama_von_meta",
    "ki_deepseek_von_deepseek",
    "ki_mistral_von_mistral_ai",
    "ki_copilot_von_microsoft",
]

DIGIHERO_CONSEQUENCE_COLS = [
    "ki_medizinische_hilfe_in_anspruch_genommen_haben_z_b_ar",
    "ki_auf_einen_arztbesuch_verzichtet_haben",
    "ki_hat_der_austausch_mit_einem_ki_programm_fuer_gesundh",
    "ki_hat_der_austausch_mit_einem_ki_programm_fuer_gesundh_2",
    "ki_hat_der_austausch_mit_einem_ki_programm_fuer_gesundh_3",
    "ki_hat_der_austausch_mit_einem_ki_programm_fuer_gesundh_4",
    "ki_sich_bei_emotionalen_themen_zusaetzlich_verunsichert",
]

DIGIHERO_DIAGNOSIS_COLS = [
    "Diagnose_PD", "Diagnose_DD", "Diagnose_BD", "Diagnose_AD", "Diagnose_OCD",
    "Diagnose_PTSD", "Diagnose_SD", "Diagnose_ED", "Diagnose_PBD", "Diagnose_DMD",
    "Diagnose_ADHD", "Diagnose_ASD", "Diagnose_SUD", "Diagnose_D", "Diagnose_andere",
]


def make_digihero_synthetic(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(46, 16, n).round(), 18, 86).astype(int)
    birth_year = REFERENCE_YEAR - age

    gender = rng.choice(
        ["weiblich", "männlich", "divers"],
        size=n,
        p=[0.56, 0.42, 0.02],
    )

    school = rng.choice(
        DIGIHERO_SCHOOL_VALUES,
        size=n,
        p=[0.36, 0.15, 0.26, 0.03, 0.10, 0.03, 0.02, 0.05],
    )
    vocational = rng.choice(
        DIGIHERO_VOCATIONAL_VALUES,
        size=n,
        p=[0.25, 0.10, 0.12, 0.02, 0.13, 0.11, 0.16, 0.03, 0.04, 0.03, 0.01],
    )

    employed = rng.choice(["Ja", "Nein"], size=n, p=[0.63, 0.37])

    # Latent clinical vulnerability and socioeconomic proxy.
    clinical = rng.normal(0, 1, n)
    socioeconomic = (
        np.isin(school, DIGIHERO_SCHOOL_VALUES[:2]).astype(float)
        + np.isin(vocational, DIGIHERO_VOCATIONAL_VALUES[4:8]).astype(float)
        - 0.015 * (age - 45)
        + rng.normal(0, 0.4, n)
    )

    # General AI use: more common in younger and higher-education groups.
    p_ai = sigmoid(-0.25 - 0.035 * (age - 45) + 0.55 * socioeconomic)
    ai_use = bernoulli(rng, p_ai)
    ai_use_text = np.where(ai_use == 1, "Ja", "Nein")

    # Health/mental-health AI purposes among AI users: more common with higher clinical vulnerability.
    p_med = sigmoid(-1.1 + 0.20 * socioeconomic + 0.45 * clinical)
    p_emo = sigmoid(-1.25 + 0.60 * clinical - 0.18 * (gender == "männlich"))
    med_use = (ai_use == 1) & (bernoulli(rng, p_med) == 1)
    emo_use = (ai_use == 1) & (bernoulli(rng, p_emo) == 1)

    df = pd.DataFrame({
        "participant_id": [f"DH_SYN_{i:05d}" for i in range(1, n + 1)],
        "gender_filled": gender,
        "birth_year_filled": birth_year,
        "lastpage_mds": np.where(rng.random(n) < 0.97, rng.integers(12, 24, n), np.nan),
        "ki_nutzen_sie_ki_programme_wie_z_b_chatgpt_gemini_claud": ai_use_text,
        "sozdem_sind_sie_zurzeit_erwerbstaetig": employed,
        "sozdem_welchen_hoechsten_allgemeinbildenden_schulabschl": school,
        "education_level_coded": vocational,
        "sozdem_wie_hoch_ist_das_durchschnittliche_monatliche_ne": rng.choice(
            ["unter 1.000 Euro", "1.000 bis unter 2.000 Euro", "2.000 bis unter 3.000 Euro",
             "3.000 bis unter 4.000 Euro", "4.000 Euro und mehr", "Keine Angabe"],
            size=n,
            p=[0.10, 0.18, 0.27, 0.22, 0.18, 0.05],
        ),
        "sozdem_wie_viele_personen_leben_in_ihrem_haushalt": rng.choice(
            ["1", "2", "3", "4", "5 oder mehr"], size=n, p=[0.28, 0.38, 0.16, 0.12, 0.06]
        ),
    })


    # Additional descriptive variables used in the DigiHero descriptives notebook.
    df["job_sind_sie_derzeit_berufstaetig"] = employed
    df["job_in_welcher_branche_arbeiten_sie_aktuell"] = np.where(
        employed == "Ja",
        rng.choice(["Gesundheitswesen", "Bildung und Forschung", "IT / Kommunikation", "Verwaltung", "Dienstleistung", "Sonstige"], size=n),
        "",
    )
    df["job_in_welchem_berufsbereich_sind_sie_taetig"] = np.where(
        employed == "Ja",
        rng.choice(["Akademische Tätigkeit", "Fachkraft", "Leitung", "Ausbildung", "Sonstige"], size=n),
        "",
    )
    df["Erstkontakt_nein"] = np.where(
        bernoulli(rng, sigmoid(-0.25 + 0.75 * clinical)) == 1,
        "a",
        "b",
    )
    df["Suizidversuch"] = rng.choice(["a", "b", "c"], size=n, p=[0.06, 0.89, 0.05])
    df["MEHM_GZ"] = rng.choice(["A", "B", "C", "D", "E"], size=n, p=[0.12, 0.40, 0.30, 0.13, 0.05])
    df["ki_sonstige"] = ""
    df["ki_was_sind_weitere_gruende_weshalb_sie_keine_ki_progra"] = ""
    df["ki_was_sind_weitere_gruende_weshalb_sie_keine_ki_progra_2"] = ""

    # Clinical and functioning variables.
    # PHQ-4 raw items are coded 1-4 in the notebooks and then recoded to 0-3.
    phq_base = np.clip(np.round(2 + 0.65 * clinical[:, None] + rng.normal(0, 0.7, (n, 4))), 1, 4).astype(int)
    for j in range(4):
        df[f"PHQ4_{j+1}"] = phq_base[:, j]

    df["Diagnose_selbst_dich"] = np.where(
        bernoulli(rng, sigmoid(-0.25 + 0.75 * clinical)) == 1,
        "a",
        "b",
    )
    df["Behandlung_dich"] = np.where(
        bernoulli(rng, sigmoid(-0.65 + 0.70 * clinical)) == 1,
        "a",
        "b",
    )
    eq_num = np.clip(np.round(2 + 0.75 * clinical + rng.normal(0, 0.8, n)), 1, 5).astype(int)
    df["EQ5D5L_3"] = pd.Series(eq_num).map({1: "a", 2: "b", 3: "c", 4: "d", 5: "e"}).to_numpy()

    # Diagnosis checkboxes are numeric 0/1.
    diagnosis_yes = df["Diagnose_selbst_dich"].eq("a").to_numpy()
    for col in DIGIHERO_DIAGNOSIS_COLS:
        p = np.where(diagnosis_yes, rng.uniform(0.06, 0.28), rng.uniform(0.00, 0.02))
        df[col] = bernoulli(rng, p)

    # Purpose columns use text responses; any text other than the two non-use answers is coded as use in the notebooks.
    nonuse = "hierfür nutze ich keine KI"
    open_to_use = "(bisher) kein Bedarf, würde KI aber dafür nutzen"
    use_options = ["selten", "manchmal", "häufig"]

    for col in DIGIHERO_MEDICAL_PURPOSE_COLS:
        vals = np.full(n, "", dtype=object)
        vals[ai_use == 1] = np.where(med_use[ai_use == 1],
                                     rng.choice(use_options, size=(ai_use == 1).sum(), p=[0.45, 0.40, 0.15]),
                                     rng.choice([nonuse, open_to_use], size=(ai_use == 1).sum(), p=[0.78, 0.22]))
        df[col] = vals

    for col in DIGIHERO_EMOTIONAL_PURPOSE_COLS:
        vals = np.full(n, "", dtype=object)
        vals[ai_use == 1] = np.where(emo_use[ai_use == 1],
                                     rng.choice(use_options, size=(ai_use == 1).sum(), p=[0.50, 0.35, 0.15]),
                                     rng.choice([nonuse, open_to_use], size=(ai_use == 1).sum(), p=[0.75, 0.25]))
        df[col] = vals

    # Tools used and non-use reasons.
    for col in DIGIHERO_TOOL_COLS:
        vals = np.full(n, "", dtype=object)
        vals[ai_use == 1] = rng.choice(["selected", ""], size=(ai_use == 1).sum(), p=[0.35, 0.65])
        df[col] = vals
    # Ensure ChatGPT is common enough among users.
    df.loc[ai_use == 1, "ki_chatgpt_von_openai"] = rng.choice(
        ["selected", ""], size=(ai_use == 1).sum(), p=[0.85, 0.15]
    )

    for col in DIGIHERO_REASON_COLS_GENERAL:
        vals = np.full(n, "", dtype=object)
        vals[ai_use == 0] = rng.choice(["selected", ""], size=(ai_use == 0).sum(), p=[0.25, 0.75])
        df[col] = vals

    no_health_use = (ai_use == 1) & (~med_use) & (~emo_use)
    for col in DIGIHERO_REASON_COLS_HEALTH:
        vals = np.full(n, "", dtype=object)
        vals[no_health_use] = rng.choice(["selected", ""], size=no_health_use.sum(), p=[0.22, 0.78])
        df[col] = vals

    # Consequences/downstream outcomes among health or emotional users.
    health_or_emo = med_use | emo_use
    for col in DIGIHERO_CONSEQUENCE_COLS:
        vals = np.full(n, "", dtype=object)
        vals[health_or_emo] = rng.choice(["Ja", "Nein"], size=health_or_emo.sum(), p=[0.25, 0.75])
        df[col] = vals

    # Side effects: relationship item uses negative numeric values; dependency/decision use agreement text.
    side_p = sigmoid(-2.0 + 0.55 * clinical + 0.45 * health_or_emo.astype(float) + 0.25 * (gender == "männlich"))
    social_yes = (ai_use == 1) & (bernoulli(rng, side_p * 0.60) == 1)
    dep_yes = (ai_use == 1) & (bernoulli(rng, side_p) == 1)
    dec_yes = (ai_use == 1) & (bernoulli(rng, side_p * 0.75) == 1)

    df["ki_mein_verhaeltnis_zu_meinen_freunden_ist_seit_meiner"] = np.where(
        ai_use == 1,
        np.where(social_yes, rng.choice([-1, -2, -3], size=n), rng.choice([0, 1, 2, 3], size=n)),
        "",
    )
    agree_yes = ["trifft ein wenig zu", "trifft teilweise zu", "trifft völlig zu"]
    agree_no = ["trifft gar nicht zu"]
    df["ki_ai_dependency"] = np.where(
        ai_use == 1,
        np.where(dep_yes, rng.choice(agree_yes, size=n), rng.choice(agree_no, size=n)),
        "",
    )
    df["ki_decision_difficulty"] = np.where(
        ai_use == 1,
        np.where(dec_yes, rng.choice(agree_yes, size=n), rng.choice(agree_no, size=n)),
        "",
    )
    df["ki_ich_halte_die_antworten_die_ich_von_einem_ki_program"] = np.where(
        ai_use == 1,
        rng.choice(["trifft gar nicht zu", "trifft ein wenig zu", "trifft teilweise zu", "trifft völlig zu"],
                   size=n, p=[0.20, 0.35, 0.30, 0.15]),
        "",
    )

    # HiTOP: letter-coded a-e. Notebooks compute both HiTOP_1..28 and HiTOP_1..8.
    hitop_probs = np.clip(0.20 + 0.12 * clinical, 0.05, 0.55)
    for i in range(1, 29):
        levels = np.clip(np.round(1 + rng.binomial(4, hitop_probs)), 1, 5).astype(int)
        df[f"HiTOP_{i}"] = pd.Series(levels).map({1: "a", 2: "b", 3: "c", 4: "d", 5: "e"}).to_numpy()

    # DSM5CC numeric items and WEMWBS numeric items.
    for col in ["DSM5CC_3", "DSM5CC_6", "DSM5CC_7", "DSM5CC_8a", "DSM5CC_10", "DSM5CC_15", "DSM5CC_9"]:
        df[col] = np.clip(np.round(1 + 0.75 * clinical + rng.normal(0, 1, n)), 0, 4).astype(int)

    for i in range(1, 15):
        # Higher wellbeing when clinical vulnerability is lower.
        df[f"WEMWBS{i}"] = np.clip(np.round(4 - 0.55 * clinical + rng.normal(0, 0.8, n)), 1, 5).astype(int)

    # Loneliness items used in mediation/sensitivity blocks.
    for col in ["loneliness_2", "loneliness_3", "Loneliness_4", "loneliness_5", "loneliness_6", "loneliness_7"]:
        df[col] = np.clip(np.round(2 + 0.70 * clinical + rng.normal(0, 0.8, n)), 1, 5).astype(int)
    df["loneliness_9"] = np.clip(np.round(rng.gamma(shape=2.0, scale=2.0, size=n)), 0, 30).astype(int)

    return df


# ---------------------------------------------------------------------
# PSYMPACT synthetic data
# ---------------------------------------------------------------------

PSYMPACT_RENAME_MAP = {
    # IDs / timing
    "p_0001": "id",
    "lfdn": "case_id",
    "date_of_last_access": "last_access_date",

    # T0 sociodemographics
    "v_12": "age",
    "v_11": "gender",
    "v_13": "education",
    "v_1024": "education_other_text",
    "v_1025": "vocational_degree",
    "v_1026": "vocational_degree_other_text",

    # T0 diagnoses / conditions
    "v_1310": "dx_hypertension",
    "v_1311": "dx_allergy",
    "v_1312": "dx_chronic_back_pain",
    "v_1313": "dx_sleep_disorder",
    "v_1314": "dx_joint_disease_arthrosis_rheuma",
    "v_1315": "dx_psych",
    "v_1316": "dx_migraine",
    "v_1317": "dx_heart_disease",
    "v_1318": "dx_chronic_bronchitis",
    "v_1319": "dx_diabetes",
    "v_1320": "dx_osteoporosis",
    "v_1321": "dx_liver_disease_fattyliver_hepatitis_cirrhosis",
    "v_1322": "dx_asthma",
    "v_1323": "dx_stroke",
    "v_1324": "dx_cancer",
    "v_1325": "dx_none_of_these_selected",
    "v_1333": "dx_no_answer_selected",

    # EQ-5D
    "v_1509": "eq5d_usual_activities",
    "v_1512": "eq5d_vas_today",

    # Employment / social
    "v_15": "employ_student",
    "v_16": "employ_parttime",
    "v_17": "employ_fulltime",
    "v_18": "employ_carework",
    "v_19": "employ_unemployed",
    "v_20": "employ_retired",
    "v_21": "employ_work_disabled",
    "v_22": "relationship_status",
    "v_26": "friends_meet_freq",

    # PHQ-9 items
    "v_688": "phq_interest",
    "v_689": "phq_depressed",
    "v_690": "phq_sleep",
    "v_691": "phq_tired",
    "v_692": "phq_appetite",
    "v_693": "phq_failure",
    "v_694": "phq_concentration",
    "v_695": "phq_psychomotor",
    "v_696": "phq_suicidal",

    # GAD-7 items
    "v_697": "gad_nervous",
    "v_698": "gad_control_worry",
    "v_699": "gad_excess_worry",
    "v_700": "gad_relax",
    "v_701": "gad_restless",
    "v_702": "gad_irritable",
    "v_703": "gad_afraid",

    # Mental health service use
    "v_221": "mh_psychotherapy_6m",
    "v_222": "mh_psychiatry_med_6m",
    "v_223": "mh_clinic_psych_selected",
    "v_224": "mh_clinic_psych_days",
    "v_225": "mh_clinic_psychosomatic_selected",
    "v_226": "mh_clinic_psychosomatic_days",
    "v_227": "mh_clinic_dayclinic_selected",
    "v_228": "mh_clinic_dayclinic_days",
    "v_229": "mh_clinic_er_selected",
    "v_230": "mh_clinic_er_days",
    "v_231": "mh_clinic_detox_selected",
    "v_232": "mh_clinic_detox_days",
    "v_233": "mh_clinic_rehab_selected",
    "v_234": "mh_clinic_rehab_days",
    "v_235": "mh_clinic_other_selected",
    "v_236": "mh_clinic_other_text",
    "v_304": "mh_clinic_none_selected",

    # AI use
    "v_1628": "ai_use_any",
    "v_1629": "ai_nouse_no_need",
    "v_1630": "ai_nouse_privacy_security",
    "v_1631": "ai_nouse_no_trust",
    "v_1632": "ai_nouse_no_knowhow",
    "v_1633": "ai_nouse_cost",
    "v_1634": "ai_nouse_ethics",
    "v_1635": "ai_nouse_other_selected",
    "v_1636": "ai_nouse_other_text",

    "v_1637": "ai_prog_chatgpt",
    "v_1638": "ai_prog_gemini",
    "v_1639": "ai_prog_claude",
    "v_1640": "ai_prog_grok",
    "v_1641": "ai_prog_perplexity",
    "v_1642": "ai_prog_llama",
    "v_1643": "ai_prog_deepseek",
    "v_1644": "ai_prog_mistral",
    "v_1645": "ai_prog_copilot",
    "v_1646": "ai_prog_other_selected",

    "v_1647": "ai_use_health",
    "v_1648": "ai_health_nouse_no_need",
    "v_1649": "ai_health_nouse_misinformation_fear",
    "v_1650": "ai_health_nouse_privacy",
    "v_1651": "ai_health_nouse_liability_unclear",
    "v_1652": "ai_health_nouse_no_knowhow",
    "v_1653": "ai_health_nouse_ethics",
    "v_1654": "ai_health_nouse_other_selected",
    "v_1655": "ai_health_nouse_other_text",

    "v_1664": "ai_health_symptom_check",
    "v_1669": "ai_health_explain_med_docs",
    "v_1670": "ai_health_fitness_nutrition",
    "v_1671": "ai_health_psych_emotional",

    "v_1673": "ai_health_avoided_doctor",
    "v_1674": "ai_health_prepared_doctor_visit",
    "v_1675": "ai_health_self_treatment",
    "v_1678": "ai_psych_increased_worry",
    "v_1679": "ai_health_doctor_visit_triggered",
    "v_1683": "ai_health_lifestyle_change",
    "v_1684": "ai_psych_found_comfort",

    "v_1685": "ai_psych_sit_anxiety_worry",
    "v_1686": "ai_psych_sit_self_doubt_low_mood",
    "v_1687": "ai_psych_sit_loneliness",
    "v_1688": "ai_psych_sit_relationship_conflict",
    "v_1689": "ai_psych_sit_self_reflection",
    "v_1690": "ai_psych_sit_grief_loss",
    "v_1691": "ai_psych_sit_impulsive_or_substance",
    "v_1692": "ai_psych_sit_acute_crisis",
    "v_1693": "ai_psych_sit_other_selected",
    "v_1694": "ai_psych_sit_other_text",

    "v_1700": "ai_answer_quality",
    "v_1701": "ai_friends_relationship_change",
    "v_1702": "ai_feel_dependent",
    "v_1703": "ai_hard_to_decide_alone",

    # Additional HiTOP / DSM-5 CC / p-factor source variables
    "v_1010": "dsm5cc_psy_01",
    "v_1011": "dsm5cc_psy_02",
    "v_1012": "dsm5cc_psy_03",
    "v_1013": "dsm5cc_psy_04",
    "v_1015": "dsm5cc_trauma",
    "v_1018": "dsm5cc_dis_01",
    "v_1019": "dsm5cc_dis_02",
    "v_1020": "dsm5cc_dis_03",

    "v_1534": "p_item_01",
    "v_1535": "p_item_02",
    "v_1536": "p_item_03",
    "v_1538": "p_item_04",
    "v_1621": "p_item_05",
    "v_1622": "p_item_06",
    "v_1623": "p_item_07",
    "v_1624": "p_item_08",
}

for _i in range(712, 748):
    PSYMPACT_RENAME_MAP[f"v_{_i}"] = f"pid5bfm_{_i - 711:02d}"


PSYMPACT_OUTPUT_COLUMNS = [
    "p_0001",
    "date_of_last_access",
    "v_15", "v_16", "v_17", "v_18", "v_19", "v_20", "v_21", "v_22", "v_26",
    "v_688", "v_689", "v_690", "v_691", "v_692", "v_693", "v_694", "v_695", "v_696",
    "v_697", "v_698", "v_699", "v_700", "v_701", "v_702", "v_703",
    "v_712", "v_713", "v_714", "v_715", "v_716", "v_717", "v_718", "v_719",
    "v_720", "v_721", "v_722", "v_723", "v_724", "v_725", "v_726", "v_727",
    "v_728", "v_729", "v_730", "v_731", "v_732", "v_733", "v_734", "v_735",
    "v_736", "v_737", "v_738", "v_739", "v_740", "v_741", "v_742", "v_743",
    "v_744", "v_745", "v_746", "v_747",
    "v_1509",
    "v_1628", "v_1629", "v_1630", "v_1631", "v_1632", "v_1633", "v_1634", "v_1635", "v_1636",
    "v_1637", "v_1638", "v_1639", "v_1640", "v_1641", "v_1642", "v_1643", "v_1644", "v_1645", "v_1646",
    "v_1647", "v_1648", "v_1649", "v_1650", "v_1651", "v_1652", "v_1653", "v_1654", "v_1655",
    "v_1664", "v_1669", "v_1670", "v_1671",
    "v_1673", "v_1674", "v_1675", "v_1678", "v_1679", "v_1683", "v_1684",
    "v_1685", "v_1686", "v_1687", "v_1688", "v_1689", "v_1690", "v_1691", "v_1692", "v_1693", "v_1694",
    "v_1700", "v_1701", "v_1702", "v_1703",
    "v_12", "v_11", "v_13", "v_1025", "v_1315",
]


def make_psympact_synthetic(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(39, 13, n).round(), 18, 75).astype(int)
    gender = rng.choice([1, 2, 3, 4], size=n, p=[0.63, 0.33, 0.02, 0.02])
    education = rng.choice([2, 3, 4, 5, 6, 7], size=n, p=[0.03, 0.04, 0.12, 0.28, 0.47, 0.06])
    vocational = rng.choice([2, 3, 4, 5, 6, 7, 8, 9], size=n, p=[0.07, 0.24, 0.12, 0.14, 0.31, 0.04, 0.02, 0.06])

    clinical = rng.normal(0.55, 1.0, n)
    socioeconomic = (education >= 6).astype(float) + (vocational >= 6).astype(float) - 0.015 * (age - 40)

    p_ai = sigmoid(-0.10 - 0.025 * (age - 40) + 0.35 * socioeconomic)
    ai_use = bernoulli(rng, p_ai)
    p_health = sigmoid(-0.75 + 0.55 * clinical + 0.10 * socioeconomic)
    health_use = (ai_use == 1) & (bernoulli(rng, p_health) == 1)

    # Raw PSYMPACT data before rename.
    df = pd.DataFrame({
        "p_0001": [f"PS_SYN_{i:05d}" for i in range(1, n + 1)],
        "lfdn": np.arange(1, n + 1),
        "date_of_last_access": pd.Timestamp("2026-01-15").strftime("%Y-%m-%d"),
        "v_12": age,
        "v_11": gender,
        "v_13": education,
        "v_1024": "",
        "v_1025": vocational,
        "v_1026": "",
        "v_1327": 0,  # Included because the original notebook drops it explicitly.
    })

    # Employment dummies: selected = 1, not selected = 0.
    employment_choice = rng.choice(
        ["student", "parttime", "fulltime", "carework", "unemployed", "retired", "disabled"],
        size=n,
        p=[0.13, 0.18, 0.41, 0.05, 0.12, 0.06, 0.05],
    )
    employment_map = {
        "v_15": "student",
        "v_16": "parttime",
        "v_17": "fulltime",
        "v_18": "carework",
        "v_19": "unemployed",
        "v_20": "retired",
        "v_21": "disabled",
    }
    for raw, label in employment_map.items():
        df[raw] = (employment_choice == label).astype(int)

    df["v_22"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.42, 0.25, 0.14, 0.12, 0.07])
    df["v_26"] = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.18, 0.34, 0.27, 0.13])

    # Diagnoses / conditions.
    diagnosis_raws = [f"v_{i}" for i in range(1310, 1326)] + ["v_1333"]
    for raw in diagnosis_raws:
        df[raw] = 0
    df["v_1315"] = bernoulli(rng, sigmoid(0.35 + 0.75 * clinical))  # dx_psych
    somatic_raws = [r for r in diagnosis_raws if r not in ["v_1315", "v_1325", "v_1333"]]
    for raw in somatic_raws:
        base_p = 0.05 + 0.0025 * (age - 18)
        df[raw] = bernoulli(rng, np.clip(base_p + rng.uniform(0, 0.04), 0.02, 0.35))
    df["v_1325"] = ((df[somatic_raws + ["v_1315"]].sum(axis=1) == 0)).astype(int)

    # PHQ-9/GAD-7 are coded 1-4 in this notebook and then PHQ-4 is constructed by subtracting 1.
    for raw in [f"v_{i}" for i in range(688, 704)]:
        df[raw] = np.clip(np.round(2.0 + 0.65 * clinical + rng.normal(0, 0.75, n)), 1, 4).astype(int)

    # Service use.
    df["v_221"] = bernoulli(rng, sigmoid(-0.75 + 0.80 * clinical))  # psychotherapy
    df["v_222"] = bernoulli(rng, sigmoid(-1.10 + 0.70 * clinical))  # psychiatry/medication

    clinic_select_raws = ["v_223", "v_225", "v_227", "v_229", "v_231", "v_233", "v_235", "v_304"]
    clinic_day_raws = ["v_224", "v_226", "v_228", "v_230", "v_232", "v_234", "v_236"]
    for raw in clinic_select_raws:
        df[raw] = bernoulli(rng, sigmoid(-2.2 + 0.45 * clinical))
    for raw in clinic_day_raws:
        df[raw] = np.where(rng.random(n) < 0.12, rng.integers(1, 21, n), 0)

    # EQ-5D.
    df["v_1509"] = np.clip(np.round(2 + 0.70 * clinical + rng.normal(0, 0.8, n)), 1, 5).astype(int)
    df["v_1512"] = np.clip(np.round(72 - 10 * clinical + rng.normal(0, 12, n)), 0, 100).astype(int)

    # AI use: 1 yes, 2 no.
    df["v_1628"] = np.where(ai_use == 1, 1, 2)
    df["v_1647"] = np.where(health_use, 1, np.where(ai_use == 1, 2, 0))

    # General AI non-use reasons (checkboxes).
    for raw in [f"v_{i}" for i in range(1629, 1636)]:
        df[raw] = np.where(ai_use == 0, bernoulli(rng, 0.23), 0)
    df["v_1636"] = ""

    # AI programs used.
    for raw in [f"v_{i}" for i in range(1637, 1647)]:
        df[raw] = np.where(ai_use == 1, bernoulli(rng, 0.25), 0)
    df.loc[ai_use == 1, "v_1637"] = rng.binomial(1, 0.82, size=int((ai_use == 1).sum()))  # ChatGPT common

    # Health non-use reasons.
    for raw in [f"v_{i}" for i in range(1648, 1655)]:
        df[raw] = np.where((ai_use == 1) & (~health_use), bernoulli(rng, 0.22), 0)
    df["v_1655"] = ""

    # Medical and emotional AI use subtypes: 1-4 = selected/use, 5 = not selected/never.
    medical_raws = ["v_1664", "v_1669", "v_1670"]
    emotional_raws = ["v_1671", "v_1685", "v_1686", "v_1687", "v_1688", "v_1689", "v_1690", "v_1691", "v_1692", "v_1693"]

    p_med = sigmoid(-1.0 + 0.25 * socioeconomic + 0.30 * clinical)
    p_emo = sigmoid(-0.85 + 0.70 * clinical - 0.20 * (gender == 2))
    for raw in medical_raws:
        selected = health_use & (bernoulli(rng, p_med) == 1)
        df[raw] = np.where(selected, rng.integers(1, 5, n), 5)
        df.loc[~health_use, raw] = np.where(ai_use[~health_use] == 1, 5, 0)
    for raw in emotional_raws:
        selected = health_use & (bernoulli(rng, p_emo) == 1)
        df[raw] = np.where(selected, rng.integers(1, 5, n), 5)
        df.loc[~health_use, raw] = np.where(ai_use[~health_use] == 1, 5, 0)
    df["v_1694"] = ""

    # Health downstream consequences.
    downstream_raws = ["v_1673", "v_1674", "v_1675", "v_1678", "v_1679", "v_1683", "v_1684"]
    for raw in downstream_raws:
        selected = health_use & (bernoulli(rng, sigmoid(-1.65 + 0.35 * clinical)) == 1)
        df[raw] = np.where(selected, rng.integers(1, 5, n), 5)
        df.loc[~health_use, raw] = np.where(ai_use[~health_use] == 1, 5, 0)

    # Side effects.
    p_side = sigmoid(-1.95 + 0.55 * clinical + 0.55 * health_use.astype(float) + 0.25 * (gender == 2))
    social_yes = (ai_use == 1) & (bernoulli(rng, 0.55 * p_side) == 1)
    dep_yes = (ai_use == 1) & (bernoulli(rng, p_side) == 1)
    dec_yes = (ai_use == 1) & (bernoulli(rng, 0.75 * p_side) == 1)

    # For social item, values 1-3 are treated as negative/social side effect in the notebook.
    df["v_1701"] = np.where(ai_use == 1, np.where(social_yes, rng.integers(1, 4, n), rng.integers(4, 6, n)), 0)
    # For agreement items, 2-4 are treated as side-effect "yes"; 1 is no.
    df["v_1702"] = np.where(ai_use == 1, np.where(dep_yes, rng.integers(2, 5, n), 1), 0)
    df["v_1703"] = np.where(ai_use == 1, np.where(dec_yes, rng.integers(2, 5, n), 1), 0)
    df["v_1700"] = np.where(ai_use == 1, rng.integers(1, 5, n), 0)

    # DSM-5 CC, p-factor, PID5BF+M items. Values are positive to avoid 0->NaN recoding.
    for raw in ["v_1010", "v_1011", "v_1012", "v_1013", "v_1015", "v_1018", "v_1019", "v_1020",
                "v_1534", "v_1535", "v_1536", "v_1538", "v_1621", "v_1622", "v_1623", "v_1624"]:
        df[raw] = np.clip(np.round(2 + 0.55 * clinical + rng.normal(0, 0.8, n)), 1, 5).astype(int)

    for raw in [f"v_{i}" for i in range(712, 748)]:
        df[raw] = np.clip(np.round(2.5 + 0.45 * clinical + rng.normal(0, 0.9, n)), 1, 5).astype(int)

    # Keep exactly the PSYMPACT raw export columns required for the public demo.
    # The list is based on the column names used in the notebooks.
    missing = [c for c in PSYMPACT_OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Synthetic PSYMPACT generator is missing columns: {missing}")
    return df[PSYMPACT_OUTPUT_COLUMNS]


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo datasets for the LLM health-seeking repository.")
    parser.add_argument("--out-dir", default="data/demo", help="Output directory, relative to repository root unless absolute.")
    parser.add_argument("--n-digihero", type=int, default=3000, help="Number of synthetic DigiHero rows.")
    parser.add_argument("--n-psympact", type=int, default=1500, help="Number of synthetic PSYMPACT rows.")
    parser.add_argument("--seed", type=int, default=20260521, help="Random seed.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    digihero = make_digihero_synthetic(args.n_digihero, args.seed)
    psympact = make_psympact_synthetic(args.n_psympact, args.seed + 1)

    digihero_path = out_dir / "digihero_synthetic.csv"
    psympact_path = out_dir / "psympact_synthetic.csv"


    digihero.to_csv(digihero_path, sep=";", index=False)
    psympact.to_csv(psympact_path, sep=",", index=False)

    print("Synthetic datasets created.")
    print(f"  DigiHero:  {digihero_path} ({len(digihero):,} rows, {digihero.shape[1]:,} columns; sep=';')")
    print(f"  PSYMPACT:  {psympact_path} ({len(psympact):,} rows, {psympact.shape[1]:,} columns; sep=',')")
    print()
    print("Only these two synthetic CSV files are written by this script.")
    print("These files are synthetic demonstration data only and do not reproduce manuscript estimates.")


if __name__ == "__main__":
    main()
