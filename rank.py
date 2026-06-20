#!/usr/bin/env python3
"""
rank.py — Redrob Hackathon ranking pipeline.
Usage: python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import argparse
import pandas as pd
import numpy as np

TODAY = pd.Timestamp('2026-06-17')

CONSULTING_FIRMS = {
    'tcs', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
    'tech mahindra', 'hcl', 'mphasis', 'hexaware', 'ltimindtree', 'mindtree'
}
PRODUCT_COMPANIES = {
    'swiggy', 'razorpay', 'cred', 'flipkart', 'zomato', 'meesho', 'nykaa',
    'inmobi', 'byju', 'policybazaar', 'ola', 'zoho', 'freshworks', 'zepto',
    'phonepe', 'paytm', 'dunzo', 'groww', 'zerodha', 'sharechat'
}
RETRIEVAL_SKILLS = {
    'embeddings', 'vector search', 'semantic search', 'faiss', 'pinecone',
    'weaviate', 'qdrant', 'milvus', 'opensearch', 'elasticsearch',
    'sentence transformers', 'bm25', 'information retrieval', 'pgvector',
    'hybrid search', 'dense retrieval'
}
RANKING_SKILLS = {
    'learning to rank', 'recommendation systems', 'reranking',
    'xgboost', 'lightgbm', 'ndcg', 'mrr'
}
LLM_SKILLS = {
    'llms', 'rag', 'langchain', 'llama', 'openai', 'gpt', 'fine-tuning llms',
    'lora', 'qlora', 'peft', 'hugging face transformers', 'llamaindex', 'haystack'
}
DISQUALIFIER_DOMAINS = {
    'computer vision', 'image classification', 'object detection', 'yolo',
    'opencv', 'speech recognition', 'tts', 'asr', 'gans', 'diffusion models',
    'robotics'
}
PURE_FRAMEWORK_SKILLS = {'langchain', 'llamaindex', 'haystack'}
PREFERRED_CITIES = {'pune', 'noida', 'delhi', 'hyderabad', 'mumbai', 'gurugram', 'gurgaon'}
NON_TECHNICAL_TITLES = {'marketing', 'sales', 'hr', 'recruiter', 'operations', 'finance', 'accountant', 'manager'}
PRODUCTION_ML_SIGNALS = [
    'embedding', 'retrieval', 'ranking', 'recommendation', 'search',
    'vector', 'index', 'a/b test', 'feature store', 'inference',
    'fine-tun', 'rag', 'rerank', 'ndcg', 'latency', 'throughput'
]


def classify_company(company_name):
    name = (company_name or '').lower().strip()
    if any(c in name for c in CONSULTING_FIRMS):
        return 'consulting'
    if any(c in name for c in PRODUCT_COMPANIES):
        return 'product'
    return 'unknown'


def compute_relevance_features(row):
    skills = row['skills']
    skill_names = {s['name'].lower() for s in skills if isinstance(s, dict)}
    retrieval_hits = skill_names & RETRIEVAL_SKILLS
    ranking_hits = skill_names & RANKING_SKILLS
    llm_hits = skill_names & LLM_SKILLS
    disqualifier_hits = skill_names & DISQUALIFIER_DOMAINS
    ir_exposure = len(retrieval_hits) + len(ranking_hits)
    cv_speech_heavy = len(disqualifier_hits) > 2 and ir_exposure == 0
    llm_only_framework = (llm_hits <= PURE_FRAMEWORK_SKILLS) and (len(retrieval_hits) == 0)
    return {
        'retrieval_skill_count': len(retrieval_hits),
        'ranking_skill_count': len(ranking_hits),
        'llm_skill_count': len(llm_hits),
        'disqualifier_skill_count': len(disqualifier_hits),
        'cv_speech_heavy': int(cv_speech_heavy),
        'llm_only_framework': int(llm_only_framework),
    }


def compute_depth_features(row):
    career = row['career_history']
    total_months = product_months = consulting_months = ml_production_months = 0
    has_product_company = False
    for job in career:
        if not isinstance(job, dict):
            continue
        duration = job.get('duration_months', 0) or 0
        company_type = classify_company(job.get('company', ''))
        desc = (job.get('description', '') or '').lower()
        total_months += duration
        if company_type == 'consulting':
            consulting_months += duration
        elif company_type == 'product':
            product_months += duration
            has_product_company = True
        ml_signal_count = sum(1 for sig in PRODUCTION_ML_SIGNALS if sig in desc)
        if ml_signal_count >= 2:
            ml_production_months += duration
    consulting_only = (product_months == 0 and ml_production_months == 0)
    yoe = row['profile'].get('years_of_experience', 0) or 0
    return {
        'total_experience_months': total_months,
        'years_of_experience': yoe,
        'product_company_months': product_months,
        'consulting_months': consulting_months,
        'ml_production_months': ml_production_months,
        'has_product_company': int(has_product_company),
        'consulting_only': int(consulting_only),
        'num_jobs': len(career),
    }


def compute_availability_features(row):
    sig = row['redrob_signals']
    last_active = pd.to_datetime(sig.get('last_active_date'), errors='coerce')
    days_since_active = (TODAY - last_active).days if pd.notna(last_active) else 999
    notice_days = sig.get('notice_period_days', 90) or 90
    notice_score = 1.0 if notice_days <= 30 else (0.7 if notice_days <= 60 else 0.4)
    location = (row['profile'].get('location') or '').lower()
    country = (row['profile'].get('country') or '').lower()
    in_preferred_location = any(city in location for city in PREFERRED_CITIES)
    in_india = country in ('india', 'in', '')
    willing_to_relocate = sig.get('willing_to_relocate', False)
    if in_preferred_location:
        location_fit = 1.0
    elif in_india and willing_to_relocate:
        location_fit = 0.6
    elif (not in_india) and willing_to_relocate:
        location_fit = 0.3
    else:
        location_fit = 0.0
    return {
        'days_since_active': days_since_active,
        'open_to_work': int(sig.get('open_to_work_flag', False)),
        'notice_period_days': notice_days,
        'notice_score': notice_score,
        'recruiter_response_rate': sig.get('recruiter_response_rate', 0),
        'avg_response_time_hours': sig.get('avg_response_time_hours', 999),
        'profile_completeness': sig.get('profile_completeness_score', 0),
        'github_activity_score': sig.get('github_activity_score', -1),
        'interview_completion_rate': sig.get('interview_completion_rate', 0),
        'location_fit': location_fit,
        'willing_to_relocate': int(willing_to_relocate),
    }


def compute_disqualifier_flags(row, depth, relevance):
    career = row['career_history']
    sig = row['redrob_signals']
    last_active = pd.to_datetime(sig.get('last_active_date'), errors='coerce')
    inactive_6mo = (TODAY - last_active).days > 180 if pd.notna(last_active) else True
    low_response = sig.get('recruiter_response_rate', 0) < 0.10
    latest_title = (career[0].get('title', '') if career else '').lower()
    title_mismatch = any(t in latest_title for t in NON_TECHNICAL_TITLES)
    return {
        'flag_consulting_only': depth['consulting_only'],
        'flag_inactive_6mo': int(inactive_6mo),
        'flag_low_response_rate': int(low_response),
        'flag_title_mismatch': int(title_mismatch),
        'flag_cv_speech_heavy': relevance['cv_speech_heavy'],
    }


def detect_honeypot(row):
    reasons = []
    career = row['career_history']
    skills = row['skills']
    yoe = row['profile'].get('years_of_experience', 0) or 0
    total_months = sum(j.get('duration_months', 0) or 0 for j in career if isinstance(j, dict))

    if yoe > 0 and total_months > (yoe * 12 * 2.0):
        reasons.append('yoe_mismatch')
    for s in skills:
        if isinstance(s, dict):
            prof = (s.get('proficiency') or '').lower()
            dur = s.get('duration_months', 0) or 0
            if prof == 'expert' and dur == 0:
                reasons.append('expert_zero_duration')
    for j in career:
        if isinstance(j, dict) and (j.get('duration_months', 0) or 0) > 300:
            reasons.append('job_over_300mo')
    current_count = sum(1 for j in career if isinstance(j, dict) and j.get('is_current'))
    if current_count > 1:
        reasons.append('multi_current')
    for edu in row['education']:
        if isinstance(edu, dict):
            sy, ey = edu.get('start_year'), edu.get('end_year')
            if sy and ey and ey < sy:
                reasons.append('edu_date_invalid')
    for s in skills:
        if isinstance(s, dict):
            dur = s.get('duration_months', 0) or 0
            if total_months > 0 and total_months < 12 and dur > total_months * 10:
                reasons.append('extreme_skill_ratio')
    advanced_count = sum(
        1 for s in skills if isinstance(s, dict)
        and (s.get('proficiency') or '').lower() in ('expert', 'advanced')
    )
    if total_months > 0 and total_months <= 12 and advanced_count >= 10:
        reasons.append('advanced_overload')
    for j in career:
        if not isinstance(j, dict):
            continue
        start, end = j.get('start_date'), j.get('end_date')
        stated_dur = j.get('duration_months', 0) or 0
        if start:
            start_dt = pd.to_datetime(start, errors='coerce')
            end_dt = pd.to_datetime(end, errors='coerce') if end else TODAY
            if pd.notna(start_dt) and pd.notna(end_dt):
                actual_months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
                if abs(actual_months - stated_dur) > 6:
                    reasons.append('date_math_mismatch')
    return len(reasons) > 0


def compute_all_features(dataset):
    rows = []
    for _, row in dataset.iterrows():
        relevance = compute_relevance_features(row)
        depth = compute_depth_features(row)
        availability = compute_availability_features(row)
        disqualifiers = compute_disqualifier_flags(row, depth, relevance)
        is_honeypot = detect_honeypot(row)
        latest_title = row['career_history'][0].get('title', '') if row['career_history'] else ''
        rows.append({
            'candidate_id': row['candidate_id'],
            'latest_title': latest_title,
            **relevance, **depth, **availability, **disqualifiers,
            'is_honeypot': is_honeypot,
        })
    return pd.DataFrame(rows)


def score_candidates(df):
    scores = pd.DataFrame({'candidate_id': df['candidate_id']})

    retrieval = np.clip(df['retrieval_skill_count'], 0, 5)
    ranking = np.clip(df['ranking_skill_count'], 0, 2)
    llm = np.clip(df['llm_skill_count'], 0, 3)
    llm_adjusted = llm * (1 - df['llm_only_framework'] * 0.7)
    domain_penalty = df['cv_speech_heavy'] * 0.6
    relevance_raw = retrieval * 15 + ranking * 10 + llm_adjusted * 6
    relevance_score = (relevance_raw / relevance_raw.max() * 100) * (1 - domain_penalty)

    yoe = df['years_of_experience']
    yoe_score = np.where(yoe < 4, yoe / 4 * 60,
                np.where(yoe <= 9, 60 + (yoe - 4) / 5 * 40,
                np.where(yoe <= 14, np.maximum(50, 100 - (yoe - 9) * 4), 40)))
    product_months_norm = np.clip(df['product_company_months'] / 48, 0, 1)
    ml_prod_norm = np.clip(df['ml_production_months'] / 36, 0, 1)
    depth_raw = yoe_score * 0.30 + product_months_norm * 100 * 0.40 + ml_prod_norm * 100 * 0.30
    consulting_penalty = df['flag_consulting_only'] * 0.75
    depth_score = depth_raw * (1 - consulting_penalty)

    days_active = df['days_since_active']
    activity_score = np.where(days_active <= 30, 100,
                     np.where(days_active <= 90, 80,
                     np.where(days_active <= 180, 50,
                     np.where(days_active <= 365, 20, 5))))
    open_to_work_multiplier = np.where(df['open_to_work'] == 1, 1.0, 0.75)
    response_score = df['recruiter_response_rate'] * 100
    notice_score = np.where(df['notice_period_days'] <= 30, 100,
                   np.where(df['notice_period_days'] <= 60, 65,
                   np.where(df['notice_period_days'] <= 90, 35, 15)))
    location_bonus = df['location_fit'] * 15
    completeness = df['profile_completeness']
    availability_raw = (
        activity_score * 0.30 + response_score * 0.25 + notice_score * 0.25 +
        completeness * 0.10 + location_bonus * 0.10
    ) * open_to_work_multiplier
    availability_score = np.clip(availability_raw, 0, 100)

    disqualifier_score = (
        1.0 - df['flag_inactive_6mo'] * 0.30 - df['flag_low_response_rate'] * 0.40
        - df['flag_title_mismatch'] * 0.50 - df['flag_cv_speech_heavy'] * 0.40
    ).clip(0.05, 1.0)

    github_bonus = np.where(df['github_activity_score'] > 50, 5,
                   np.where(df['github_activity_score'] > 20, 2, 0))

    raw_score = (
        relevance_score * 0.45 + depth_score * 0.35 + availability_score * 0.20
    ) * disqualifier_score + github_bonus
    final_score = np.clip(raw_score, 0, 100)

    scores['relevance_score'] = relevance_score
    scores['depth_score'] = depth_score
    scores['availability_score'] = availability_score
    scores['final_score'] = final_score
    return scores


def generate_reasoning(row):
    parts = []
    yoe = row['years_of_experience']
    if row['retrieval_skill_count'] >= 4:
        parts.append(f"{yoe:.1f} years experience with {int(row['retrieval_skill_count'])} retrieval/search skills directly matching the JD's core requirement")
    elif row['retrieval_skill_count'] >= 1:
        parts.append(f"{yoe:.1f} years experience with some retrieval exposure ({int(row['retrieval_skill_count'])} matching skills)")
    else:
        parts.append(f"{yoe:.1f} years experience but limited direct retrieval/search skill overlap")

    if row['product_company_months'] >= 36:
        parts.append(f"{row['product_company_months']:.0f} months at verified product companies")
    elif row['product_company_months'] > 0:
        parts.append(f"{row['product_company_months']:.0f} months of product company experience")
    if row['flag_consulting_only']:
        parts.append("career is consulting-only, which the JD explicitly flags as a concern")

    avail_notes = []
    if row['notice_period_days'] > 60:
        avail_notes.append(f"{row['notice_period_days']:.0f}-day notice period is longer than the JD's stated preference")
    if not row['open_to_work']:
        avail_notes.append("not currently flagged as open to work")
    if row['days_since_active'] > 90:
        avail_notes.append(f"inactive for {row['days_since_active']:.0f} days")
    if avail_notes:
        parts.append("; ".join(avail_notes))
    elif row['notice_period_days'] <= 30 and row['open_to_work']:
        parts.append(f"{row['notice_period_days']:.0f}-day notice and actively open to work")

    return ". ".join(parts[:3]).capitalize() + "."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    print(f"Loading {args.candidates}...")
    dataset = pd.read_json(args.candidates, lines=True)

    print("Computing features and honeypot flags...")
    features_df = compute_all_features(dataset)

    eligible = features_df[~features_df['is_honeypot']].copy()
    print(f"Eligible: {len(eligible)} (excluded {features_df['is_honeypot'].sum()} honeypots)")

    print("Scoring...")
    scored = score_candidates(eligible)
    scored = scored.merge(eligible, on='candidate_id')

    scored['score_rounded'] = (scored['final_score'] / 100).round(3)
    scored_sorted = scored.sort_values(
        by=['score_rounded', 'candidate_id'], ascending=[False, True]
    ).reset_index(drop=True)

    top100 = scored_sorted.head(100).copy()
    top100['rank'] = range(1, 101)
    top100['reasoning'] = top100.apply(generate_reasoning, axis=1)

    submission = top100[['candidate_id', 'rank', 'score_rounded', 'reasoning']].copy()
    submission.columns = ['candidate_id', 'rank', 'score', 'reasoning']

    submission.to_csv(args.out, index=False)
    print(f"Wrote {len(submission)} rows to {args.out}")


if __name__ == '__main__':
    main()