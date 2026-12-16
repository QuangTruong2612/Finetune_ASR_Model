#!/usr/bin/env python3
import json
import re
import unicodedata
from jiwer import cer, wer

with open('/workspace/Finetune_ASR/continued_finetune_v39/eval_results/quang_tri_v39_comparison.json', encoding='utf-8') as f:
    data = json.load(f)

def norm(text):
    text = unicodedata.normalize('NFC', text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())

refs = [norm(d['ground_truth']) for d in data]
base = [norm(d['base_model']) for d in data]
v37 = [norm(d['v37_model']) for d in data]
v38 = [norm(d['v38_model']) for d in data]
v39 = [norm(d['v39_model']) for d in data]

print('=== 10 QUANG TRI SAMPLES QUANTITATIVE METRICS ===')
print(f'Base Model: WER = {wer(refs, base)*100:.2f}%, CER = {cer(refs, base)*100:.2f}%')
print(f'v3.7 Model: WER = {wer(refs, v37)*100:.2f}%, CER = {cer(refs, v37)*100:.2f}%')
print(f'v3.8 Model: WER = {wer(refs, v38)*100:.2f}%, CER = {cer(refs, v38)*100:.2f}%')
print(f'v3.9 Model: WER = {wer(refs, v39)*100:.2f}%, CER = {cer(refs, v39)*100:.2f}%')

print('\nPer-file Comparison:')
for i, d in enumerate(data):
    fname = d['file']
    r = refs[i]
    b = base[i]
    v7 = v37[i]
    v8 = v38[i]
    v9 = v39[i]
    print(f'\n--- {fname} ---')
    print(f'GT:   {r}')
    print(f'Base: {b} | WER: {wer(r, b)*100:.1f}%')
    print(f'v3.7: {v7} | WER: {wer(r, v7)*100:.1f}%')
    print(f'v3.8: {v8} | WER: {wer(r, v8)*100:.1f}%')
    print(f'v3.9: {v9} | WER: {wer(r, v9)*100:.1f}%')
