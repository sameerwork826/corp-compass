"""Prepare canonical company CSV/Parquet from raw CSVs.

Usage:
    python data/prepare_data.py --input data/companies_sample.csv --out data/canonical_companies.parquet
"""
import argparse
import pandas as pd
from rapidfuzz import fuzz
import re

def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize column names
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    col_map = {}
    for c in df.columns:
        lc = c.lower()
        if 'name' in lc and ('company' in lc or True):
            col_map[c] = 'company_name'
        if 'industry' in lc or 'sector' in lc:
            col_map[c] = 'industry'
        if 'description' in lc or 'summary' in lc or 'about' in lc:
            col_map[c] = 'description'
        if 'website' in lc:
            col_map[c] = 'website'
        if 'country' in lc or 'hq' in lc or 'headquarter' in lc:
            col_map[c] = 'country'
        if 'employee' in lc:
            col_map[c] = 'employee_count'
        if 'founded' in lc or 'year' in lc:
            col_map[c] = 'founded'
    df = df.rename(columns=col_map)

    # Ensure minimal fields exist
    if 'company_name' not in df:
        df['company_name'] = df.iloc[:, 0].astype(str)
    if 'description' not in df:
        df['description'] = df.get('industry', '').astype(str)

    # Clean text fields
    def clean_text(s):
        if pd.isna(s):
            return ''
        s = str(s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s

    for c in ['company_name','industry','description','website','country','employee_count','founded']:
        if c in df:
            df[c] = df[c].apply(clean_text)
        else:
            df[c] = ''

    # Create canonical doc text
    def make_doc(row):
        parts = [row.get('company_name','')]
        if row.get('industry'):
            parts.append(f"Industry: {row.get('industry')}")
        if row.get('description'):
            parts.append(row.get('description'))
        if row.get('employee_count'):
            parts.append(f"Employees: {row.get('employee_count')}")
        if row.get('country'):
            parts.append(f"HQ: {row.get('country')}")
        if row.get('website'):
            parts.append(f"Website: {row.get('website')}")
        return ' \n '.join([p for p in parts if p])

    df['canonical_doc'] = df.apply(make_doc, axis=1)
    df = df.dropna(subset=['company_name']).reset_index(drop=True)
    # assign unique id
    df['uid'] = df.index.astype(str)
    return df[['uid','company_name','industry','description','employee_count','country','website','canonical_doc']]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input, low_memory=False)
    df = canonicalize(df)
    df.to_parquet(args.out, index=False)
    print('Wrote', args.out)
