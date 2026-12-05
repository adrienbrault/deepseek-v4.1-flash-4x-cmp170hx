#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export a complete streamlined qualification or promotion receipt using a numerical allowlist."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from fill_headline import CS, CORPUS, RAW, TASKS, digest, encoded, need, number, read, sha

ROOT = Path(__file__).resolve().parents[1]
SPEC = ('output_tok_s', 'per_stream_tok_s', 'verify_step_ms', 'acceptance_length',
        'ttft_p50_ms', 'ttft_p99_ms', 'duration_s')
CODE = ('aggregate_tok_s', 'per_stream_tok_s', 'step_ms', 'accepted_per_step', 'ttft_p50_ms', 'ttft_p99_ms')


def metrics(row, fields):
    return {key: number(row[key], key) for key in fields}


def summary(report, plan, report_hash, long=None):
    server, health = report['server'], report['hardware']
    need(report['schema'] == 'headline-report/3' and report['purpose'] in ('qualification','promotion','fast')
         and report['status'] == 'MEASURED' and report['measured_names'] == [RAW], 'qualification receipt required')
    need(server['image_id'] == plan['image'] and report['cache_mode'] == 'namespace', 'served image or protocol differs')
    need(health['status'] == 'PASS' and health['same_container'] and health['http_200'] and
         all(health[k] == 0 for k in ('xid_count','volatile_ecc','vote_corrections')), 'clean device receipts required')
    need(len(health['gpus']) == 4 and all((g['gen'],g['width']) == (3,16) for g in health['gpus']), 'hardware differs')
    need(CORPUS == report['corpus_sha256'] and TASKS == report['tasks_sha256'], 'frozen coding suite differs')
    need(len(report['cells']) == (7 if long is None else 6), 'expected the six headline cells and one 300K cell')
    cells = {}
    for c in CS:
        n = 36 if c == 1 else 120
        skey = 'specbench-c1_36-c1' if c == 1 else f'specbench-subset-c{c}'
        codekey = f'code-shared-t65536-a8192-c{c}'
        spec, code = report['cells'][skey], report['cells'][codekey]
        need(spec['status'] == code['status'] == 'COMPLETE' and spec['requests'] == n
             and spec['output_tokens'] == n*256 and code['requests'] == c and code['cache_confirmed'],
             'incomplete measurements or wrong request count')
        need(math.isclose(spec['verify_step_ms'], 1000*spec['acceptance_length']/spec['per_stream_tok_s']),
             'verify step differs from measured acceptance and stream rate')
        cells[skey] = dict(metrics(spec,SPEC),requests=n,output_tokens=n*256)
        cells[codekey] = dict(metrics(code,CODE),requests=c)
    long = report['cells']['long-300k-c1'] if long is None else long
    need(long['status']=='COMPLETE' and (long['prompt_tokens'],long['completion_tokens'])==(300000,64)
         and long['prefix_hit_delta']==0, 'long decode evidence incomplete')
    cold = report['cold_64k']
    need(cold['prompt_tokens']==65536 and (cold.get('cached_tokens')==0 or cold.get('prefix_hit_delta')==0)
         and math.isclose(cold['input_tok_s'],65536/(cold['ttft_ms']/1000)), 'cold 64K evidence differs')
    start = datetime.strptime(report['starts'][0],'%Y-%m-%d %H:%M:%S Paris').replace(tzinfo=ZoneInfo('Europe/Paris')).astimezone(timezone.utc)
    return dict(schema='headline-summary/2',configuration=plan['definition'],image=plan['image'],source_sha256=digest(report_hash),
                receipt_purpose=report['purpose'],
                date_utc=start.date().isoformat(),start_utc=start.isoformat(),served_name=RAW,publication_ready=True,
                hardware={k:plan['hardware'][k] for k in ('pcie','power_cap_w_per_gpu','gpus','tp')},
                kv_pool_tokens=server['kv_pool_tokens'],health=dict(http_200=True,xids=0,volatile_ecc=0,
                    rank_votes=[{k:v[k] for k in ('rank','steps','corrected')} for v in health['rank_votes']]),
                protocols=dict(specbench=dict(requests_by_concurrency=[36,120,120],strata=6,output_tokens=256,
                    temperature=0,c1_ids_sha256=digest(report['c1_manifest']['launch_ids_sha256']),
                    parent_ids_sha256=digest(report['subset_manifest']['id_list_sha256'])),
                    cached_code=dict(shared_prefix_tokens=65536,append_tokens=8192,output_tokens=400,temperature=0,seed=15,
                                     tasks_sha256=TASKS,corpus_sha256=CORPUS)),
                cells=cells,cold_64k=dict(prompt_tokens=65536,**metrics(cold,('ttft_ms','input_tok_s'))),
                long_300k=dict(prompt_tokens=300000, output_tokens=64, input_tok_s=300000/number(long['ttft_s'],'long TTFT'),
                               **metrics(long,('ttft_s','decode_tok_s'))))


def include_c16(result, report, plan, report_hash):
    """Add the sixteen-stream cells from a separate c16 receipt of the same image and protocol."""
    server, health = report['server'], report['hardware']
    need(report['schema'] == 'headline-report-c16/1' and report['status'] == 'MEASURED'
         and report['measured_names'] == [RAW] and report['cache_mode'] == 'namespace', 'c16 receipt required')
    need(server['image_id'] == plan['image'] == result['image'], 'c16 receipt image differs')
    need(health['status'] == 'PASS' and health['same_container'] and health['http_200'] and
         all(health[k] == 0 for k in ('xid_count', 'volatile_ecc', 'vote_corrections')), 'clean c16 device receipts required')
    need(len(health['gpus']) == 4 and all((g['gen'], g['width']) == (3, 16) for g in health['gpus']), 'hardware differs')
    need(CORPUS == report['corpus_sha256'] and TASKS == report['tasks_sha256'], 'frozen coding suite differs')
    need(digest(report['subset_manifest']['id_list_sha256']) == result['protocols']['specbench']['parent_ids_sha256'],
         'c16 Spec-Bench subset differs')
    skey, codekey = 'specbench-subset-c16', 'code-shared-t65536-a8192-c16'
    need(sorted(report['cells']) == sorted((skey, codekey)), 'expected the two c16 cells')
    spec, code = report['cells'][skey], report['cells'][codekey]
    need(spec['status'] == code['status'] == 'COMPLETE' and spec['requests'] == 120 and spec['output_tokens'] == 120*256
         and code['requests'] == 16 and code['cache_confirmed'], 'incomplete c16 measurements or wrong request count')
    need(math.isclose(spec['verify_step_ms'], 1000*spec['acceptance_length']/spec['per_stream_tok_s']),
         'verify step differs from measured acceptance and stream rate')
    result['cells'][skey] = dict(metrics(spec, SPEC), requests=120, output_tokens=120*256)
    tokens = report['code_output_tokens']
    need(type(tokens) is int and tokens >= 400, 'c16 code output length missing')
    result['cells'][codekey] = dict(metrics(code, CODE), requests=16, output_tokens_per_stream=tokens)
    result['protocols']['specbench']['requests_by_concurrency'] = [36, 120, 120, 120]
    start = datetime.strptime(report['starts'][0], '%Y-%m-%d %H:%M:%S Paris').replace(tzinfo=ZoneInfo('Europe/Paris')).astimezone(timezone.utc)
    result['c16'] = dict(source_sha256=digest(report_hash), receipt_purpose=report['purpose'], start_utc=start.isoformat(),
                         kv_pool_tokens=server['kv_pool_tokens'],
                         rank_votes=[{k: v[k] for k in ('rank', 'steps', 'corrected')} for v in health['rank_votes']],
                         code_tasks='the first 16 frozen tasks (c1, c4 and c8 use tasks 1, 2-5 and 6-13)',
                         code_output_tokens=tokens)


def include_server_timing(result, counters):
    current = counters["current"]
    long = result["long_300k"]
    need(current["request_decode_time_seconds_count"] == 1
         and current["request_generation_tokens_sum"] == long["output_tokens"] == 64,
         "server counter delta must isolate the same 64-token request")
    duration = number(current["request_decode_time_seconds_sum"], "server decode seconds")
    rate = (long["output_tokens"] - 1) / duration
    need(math.isclose(current["decode_tokens_after_first_per_second"], rate), "server decode rate differs")
    long.update(client_inter_chunk_tok_s=long["decode_tok_s"], server_after_first_tok_s=rate,
                server_decode_seconds=duration)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plan',type=Path,default=ROOT/'config/served.json')
    parser.add_argument('--server-300k',type=Path,help='isolated public 300K server counter deltas')
    parser.add_argument('--long-300k',type=Path,help='300K replay from the production check, for a receipt without its own 300K cell')
    parser.add_argument('--c16',type=Path,help='separate sixteen-stream receipt of the same image (headline-report-c16/1)')
    args=parser.parse_args()
    result=summary(read(args.report),read(args.plan),sha(args.report),None if args.long_300k is None else read(args.long_300k))
    if args.server_300k is not None:
        include_server_timing(result,read(args.server_300k))
    if args.c16 is not None:
        include_c16(result,read(args.c16),read(args.plan),sha(args.c16))
    args.output.write_text(encoded(result))
